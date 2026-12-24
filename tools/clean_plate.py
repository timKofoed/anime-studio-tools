#!/usr/bin/env python3
"""Fill the hole left by a cut-out, using the LaMa TorchScript weight.

Pads the image and mask to a multiple of 8, as the model requires.
Dilate the mask (default 25 px) so the fringe is filled too.

    python clean_plate.py PANEL.png MASK.png --output PLATE.png \
        --dilate 25 --model /path/to/big-lama.pt

The simple-lama-inpainting pip package is not used: it failed to install
on Python 3.13. This script loads big-lama.pt with torch.jit directly.
The weight is at:
https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image


LAMA_URL = (
    "https://github.com/enesmsahin/simple-lama-inpainting/"
    "releases/download/v0.1.0/big-lama.pt"
)


def resolve_model_path(explicit: str | None = None) -> tuple[Path, list[Path]]:
    """Resolve big-lama.pt from explicit path or standard anime-studio locations."""
    if explicit:
        p = Path(explicit)
        return p, [p]
    candidates: list[Path] = []
    env_root = os.environ.get("ANIME_STUDIO")
    if env_root:
        candidates.append(Path(env_root) / "models" / "big-lama.pt")
    candidates.append(Path(__file__).resolve().parent.parent / "models" / "big-lama.pt")
    candidates.append(Path("/workspace/anime-studio/models/big-lama.pt"))
    candidates.append(Path("big-lama.pt"))
    for c in candidates:
        if c.is_file():
            return c, candidates
    return candidates[0], candidates


def blend_plate(
    src: np.ndarray,
    inpainted: np.ndarray,
    mask: np.ndarray,
    feather: int = 5,
) -> np.ndarray:
    """Blend inpainted pixels into src using a feathered (or hard when feather<=0) mask."""
    alpha = (mask >= 128).astype(np.float32)
    if feather > 0:
        import cv2

        k = feather * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    a = alpha[:, :, np.newaxis]
    blended = inpainted.astype(np.float32) * a + src.astype(np.float32) * (1.0 - a)
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ceil_modulo(x: int, mod: int) -> int:
    if x % mod == 0:
        return x
    return (x // mod + 1) * mod


def to_chw01(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.array(image)
    else:
        arr = image.copy()
    if arr.ndim == 3:
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.ndim == 2:
        arr = arr[np.newaxis, ...]
    else:
        raise ValueError(f"expected a 2D or 3D array, got shape {arr.shape}")
    return arr.astype(np.float32) / 255.0


def pad_to_modulo(img: np.ndarray, mod: int) -> np.ndarray:
    _, height, width = img.shape
    return np.pad(
        img,
        ((0, 0), (0, ceil_modulo(height, mod) - height), (0, ceil_modulo(width, mod) - width)),
        mode="symmetric",
    )


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Grow the hole by about `px` pixels. `px` is the kernel width, as in the
    tested default (a 25×25 kernel, roughly a 12 px radius)."""
    if px <= 0:
        return mask
    import cv2

    k = px if px % 2 == 1 else px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel)


def inpaint(
    image_rgb: Image.Image,
    mask_l: np.ndarray,
    model: torch.jit.ScriptModule,
    device: torch.device,
    modulo: int = 8,
) -> Image.Image:
    """Run LaMa. mask_l is a uint8 array, 255 = region to fill."""
    h, w = mask_l.shape[:2]
    img = pad_to_modulo(to_chw01(image_rgb), modulo)
    msk = pad_to_modulo(to_chw01(mask_l), modulo)
    img_t = torch.from_numpy(img).unsqueeze(0).to(device)
    msk_t = ((torch.from_numpy(msk).unsqueeze(0).to(device) > 0) * 1).float()
    with torch.inference_mode():
        out = model(img_t, msk_t)
    arr = out[0].permute(1, 2, 0).detach().cpu().numpy()
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr[:h, :w], mode="RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="input panel")
    ap.add_argument("mask", help="cut-out mask (white = hole)")
    ap.add_argument("--output", "-o", required=True, help="clean plate PNG")
    ap.add_argument("--dilate", type=int, default=25, help="mask dilation in px (default: 25)")
    ap.add_argument(
        "--model",
        default=None,
        help="path to big-lama.pt (default: $ANIME_STUDIO/models/big-lama.pt, <script>/../models/big-lama.pt, /workspace/anime-studio/models/big-lama.pt, ./big-lama.pt)",
    )
    ap.add_argument(
        "--feather",
        type=int,
        default=5,
        help="boundary feather radius in px for blending inpainted hole (0 for hard edge; default: 5)",
    )
    ap.add_argument("--add-box", action="append", default=[], metavar="X1,Y1,X2,Y2",
                    help="also fill this box (speech bubbles, captions); repeatable")
    ap.add_argument("--device", help="cpu, mps, or cuda (default: mps if present, else cpu)")
    args = ap.parse_args()

    model_path, searched = resolve_model_path(args.model)
    if not model_path.is_file():
        tried = "\n  ".join(str(p) for p in searched)
        print(
            f"LaMa weight not found (tried:\n  {tried})\nDownload it from:\n  {LAMA_URL}",
            file=sys.stderr,
        )
        return 2

    device = pick_device(args.device)
    image = Image.open(args.image).convert("RGB")
    mask = np.array(Image.open(args.mask).convert("L"))
    if mask.shape[:2] != (image.height, image.width):
        print(
            f"mask size {mask.shape[1]}x{mask.shape[0]} does not match "
            f"image {image.width}x{image.height}",
            file=sys.stderr,
        )
        return 1
    for box in args.add_box:
        x1, y1, x2, y2 = [int(v) for v in box.split(",")]
        mask[max(0, y1):y2, max(0, x1):x2] = 255
    mask = dilate_mask(mask, args.dilate)

    model = torch.jit.load(str(model_path), map_location=device)
    model.eval()
    model.to(device)

    plate = inpaint(image, mask, model, device)
    # Keep the original pixels outside the (dilated) hole. LaMa returns a full
    # image and can shift those pixels slightly; the plate should only change
    # where something was removed.
    src = np.array(image)
    out = blend_plate(src, np.array(plate), mask, feather=args.feather)
    plate = Image.fromarray(out, mode="RGB")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plate.save(out_path)
    print(f"plate {out_path}  ({plate.width}x{plate.height}, device={device})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
