#!/usr/bin/env python3
"""Cut an element out of a still panel with BiRefNet (via rembg).

Cleans the mask by zeroing --exclude boxes and keeping the largest
connected component.

    python cutout.py PANEL.png --mask MASK.png --cutout CUT.png \
        --model birefnet-general --exclude 730,0,1080,200

    python cutout.py PANEL.png --mask MASK.png --cutout CUT.png \
        --on-green GREEN.png --green-size 1280x720
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in text.replace("x", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"box must be x1,y1,x2,y2 (got {text!r})"
        )
    x1, y1, x2, y2 = parts
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def filter_components(
    alpha: np.ndarray,
    min_area_frac: float = 1.0,
    keep_all: bool = False,
) -> np.ndarray:
    """Keep connected components meeting min_area_frac * largest_area, preserving soft alpha."""
    if keep_all or min_area_frac <= 0.0:
        return alpha.copy()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        (alpha > 0).astype(np.uint8), connectivity=8
    )
    if n <= 1:
        return np.zeros_like(alpha)
    # Label 0 is the background.
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest = int(areas.max())
    if min_area_frac >= 1.0:
        keep_mask = labels == (1 + int(np.argmax(areas)))
    else:
        thresh = min_area_frac * largest
        keep_labels = [1 + i for i, area in enumerate(areas) if area >= thresh]
        keep_mask = np.isin(labels, keep_labels)
    return np.where(keep_mask, alpha, 0).astype(alpha.dtype)


def largest_component(alpha: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component, preserving soft alpha values."""
    return filter_components(alpha, min_area_frac=1.0, keep_all=False)



def apply_keeps(mask: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Zero everything outside the union of keep boxes. No-op if boxes is empty."""
    if not boxes:
        return mask
    h, w = mask.shape[:2]
    keep = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        keep[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    out = mask.copy()
    out[~keep] = 0
    return out


def apply_excludes(mask: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    out = mask.copy()
    h, w = out.shape[:2]
    for x1, y1, x2, y2 in boxes:
        out[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
    return out


def on_green(
    rgba: np.ndarray,
    size: tuple[int, int],
    color: tuple[int, int, int] = (0, 255, 0),
    margin: int = 16,
) -> np.ndarray:
    """Paste the cut-out (tight bbox + margin), scaled, onto a flat green canvas.

    `size` is (width, height). `color` is BGR, matching OpenCV.
    """
    cw, ch = size
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    canvas[:] = color
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0:
        return canvas
    x1, x2 = max(0, xs.min() - margin), min(rgba.shape[1], xs.max() + 1 + margin)
    y1, y2 = max(0, ys.min() - margin), min(rgba.shape[0], ys.max() + 1 + margin)
    crop = rgba[y1:y2, x1:x2]
    scale = min(cw / crop.shape[1], ch / crop.shape[0])
    nw, nh = max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    x0 = (cw - nw) // 2
    y0 = (ch - nh) // 2
    a = (resized[:, :, 3:4].astype(np.float32) / 255.0)
    rgb = resized[:, :, :3].astype(np.float32)
    region = canvas[y0 : y0 + nh, x0 : x0 + nw].astype(np.float32)
    canvas[y0 : y0 + nh, x0 : x0 + nw] = np.clip(
        region * (1.0 - a) + rgb * a, 0, 255
    ).astype(np.uint8)
    return canvas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", help="input panel (PNG or JPEG)")
    ap.add_argument("--mask", required=True, help="output cleaned mask PNG")
    ap.add_argument(
        "--cutout",
        help="output RGBA cut-out (original colour, cleaned alpha)",
    )
    ap.add_argument(
        "--model",
        default="birefnet-general",
        help="rembg session name (default: birefnet-general)",
    )
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        type=parse_box,
        help="box to drop from the mask, x1,y1,x2,y2; repeatable",
    )
    ap.add_argument(
        "--keep",
        action="append",
        default=[],
        type=parse_box,
        help="keep only pixels inside this box, x1,y1,x2,y2; repeatable (union)",
    )
    ap.add_argument(
        "--keep-all",
        action="store_true",
        help="keep all connected components (do not drop disconnected parts/accessories)",
    )
    ap.add_argument(
        "--min-area-frac",
        type=float,
        default=1.0,
        help="keep components with area >= FRAC * largest component (default: 1.0 = largest only)",
    )
    ap.add_argument(
        "--on-green",
        help="optional flat-green PNG of the cut-out, for an image-to-video pass",
    )
    ap.add_argument(
        "--green-size",
        default="1280x720",
        help="canvas size for --on-green (default: 1280x720)",
    )
    args = ap.parse_args()

    try:
        from rembg import new_session, remove
    except ImportError:
        print("cutout.py needs rembg. pip install 'rembg[cpu]'", file=sys.stderr)
        return 2

    src_path = Path(args.image)
    pil = Image.open(src_path).convert("RGB")
    session = new_session(args.model)
    rgba_pil = remove(pil, session=session)
    rgba = np.array(rgba_pil)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        print("rembg did not return an RGBA image", file=sys.stderr)
        return 1

    alpha = rgba[:, :, 3]
    mask = apply_excludes(alpha, args.exclude)
    mask = apply_keeps(mask, args.keep)
    mask = filter_components(
        mask,
        min_area_frac=args.min_area_frac,
        keep_all=args.keep_all,
    )

    orig = np.array(pil)
    # OpenCV wants BGR for the colour channels of the cut-out we write later;
    # keep RGB here and convert on write.
    cleaned_rgba = np.dstack([orig, mask])

    mask_path = Path(args.mask)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask, mode="L").save(mask_path)
    print(f"mask {mask_path}  ({int((mask > 0).sum())} px)")

    if args.cutout:
        cut_path = Path(args.cutout)
        cut_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cleaned_rgba, mode="RGBA").save(cut_path)
        print(f"cutout {cut_path}")

    if args.on_green:
        w_s, h_s = args.green_size.lower().split("x")
        bgr_a = np.dstack([cv2.cvtColor(orig, cv2.COLOR_RGB2BGR), mask])
        green = on_green(bgr_a, (int(w_s), int(h_s)))
        green_path = Path(args.on_green)
        green_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(green_path), green)
        print(f"on-green {green_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
