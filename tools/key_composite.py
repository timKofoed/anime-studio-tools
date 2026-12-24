#!/usr/bin/env python3
"""Chroma-key an image-to-video clip and composite it onto a clean plate.

The i2v clip should be a cut-out against flat green, with matching first and
last frames if it needs to loop. The key uses a green-minus-red/blue
threshold, a despill on the green channel, and a small erode (choke) so a
fringe does not remain on hair or fur.

    python key_composite.py --plate PLATE.png --i2v CHAR_GREEN.mp4 \
        --output OUT.mp4 --x 200 --width 648 \
        --protect 730,0,1080,200

    # Keep procedural fire/embers from a local render, punching a hole
    # for the character so the plate shows through underneath:
    python key_composite.py --plate PLATE.png --i2v CHAR_GREEN.mp4 \
        --background LOCAL.mp4 --hole-mask MASK.png \
        --output OUT.mp4 --x 200 --width 648 \
        --protect 730,0,1080,200
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in text.replace("x", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"box must be x1,y1,x2,y2 (got {text!r})")
    x1, y1, x2, y2 = parts
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def read_frames(path: str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame.astype(np.float32))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames in {path}")
    return frames


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img.astype(np.float32)


def protect_mask(h: int, w: int, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    prot = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in boxes:
        prot[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = True
    return prot


def chroma_alpha(
    frame: np.ndarray,
    key_minus: float,
    key_range: float,
    choke: int,
    blur: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR frame copy, alpha 0..1). Green is the key colour."""
    out = frame.copy()
    b, g, r = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    key = np.clip((g - np.maximum(r, b) - key_minus) / key_range, 0, 1)
    alpha = 1.0 - key
    if choke > 0:
        k = np.ones((choke, choke), np.uint8)
        alpha = cv2.erode(alpha, k)
    if blur >= 3:
        alpha = cv2.GaussianBlur(alpha, (blur | 1, blur | 1), 0)
    return out, alpha


def despill(frame: np.ndarray, amount: float) -> np.ndarray:
    """Pull spilled green back toward the max of red and blue."""
    out = frame.copy()
    b, g, r = out[:, :, 0], out[:, :, 1], out[:, :, 2]
    out[:, :, 1] = np.minimum(g, np.maximum(r, b) + amount)
    return out


def hole_weight(mask_path: str, h: int, w: int, dilate: int, blur: int) -> np.ndarray:
    m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(mask_path)
    if m.shape != (h, w):
        raise ValueError(f"hole mask size {m.shape[1]}x{m.shape[0]} != {w}x{h}")
    hole = (m > 127).astype(np.uint8)
    if dilate > 0:
        hole = cv2.dilate(hole, np.ones((dilate, dilate), np.uint8))
    weight = hole.astype(np.float32)
    if blur >= 3:
        weight = cv2.GaussianBlur(weight, (blur | 1, blur | 1), 0)
    return weight


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    h, w = frames[0].shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for frame in frames:
        proc.stdin.write(np.clip(frame, 0, 255).astype(np.uint8).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited {rc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plate", required=True, help="clean background plate")
    ap.add_argument("--i2v", required=True, help="character (or object) on flat green, as a video")
    ap.add_argument("--output", "-o", required=True, help="output MP4")
    ap.add_argument("--background", help="optional video used as the scene under the keyed layer (for example a local fire pass)")
    ap.add_argument("--hole-mask", help="mask of the keyed subject; used with --background to let the plate show through")
    ap.add_argument("--hole-dilate", type=int, default=25)
    ap.add_argument("--hole-blur", type=int, default=15)
    ap.add_argument("--x", type=int, default=0, help="left edge of the keyed layer on the plate")
    ap.add_argument("--width", type=int, help="width of the keyed layer; default is the i2v frame width, scaled to the plate height")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--key-minus", type=float, default=40, help="green minus max(r,b) threshold")
    ap.add_argument("--key-range", type=float, default=60, help="softness of the key above the threshold")
    ap.add_argument("--choke", type=int, default=3, help="erode the alpha, in px, to trim a green fringe")
    ap.add_argument("--despill", type=float, default=10, help="how far green may exceed max(r,b) after despill")
    ap.add_argument("--blur", type=int, default=3, help="alpha blur after the choke")
    ap.add_argument(
        "--protect",
        action="append",
        default=[],
        type=parse_box,
        help="box where the keyed layer is forced off, x1,y1,x2,y2; repeatable (speech bubbles)",
    )
    args = ap.parse_args()

    plate = load_bgr(args.plate)
    h, w = plate.shape[:2]
    i2v = read_frames(args.i2v)
    bg_frames = read_frames(args.background) if args.background else None

    cw = args.width if args.width else int(round(i2v[0].shape[1] * (h / i2v[0].shape[0])))
    cw = max(1, min(cw, w - args.x)) if args.x < w else 0
    if cw <= 0:
        print("--x is outside the plate", file=sys.stderr)
        return 1

    n = len(i2v)
    if bg_frames is not None:
        n = min(n, len(bg_frames))
    resized = [
        cv2.resize(f, (cw, h), interpolation=cv2.INTER_LANCZOS4) for f in i2v[:n]
    ]

    hole = None
    if args.hole_mask:
        hole = hole_weight(args.hole_mask, h, w, args.hole_dilate, args.hole_blur)
    prot = protect_mask(h, w, args.protect)

    out_frames = []
    for i in range(n):
        if bg_frames is not None:
            bg = bg_frames[i]
            if hole is not None:
                bg = bg * (1.0 - hole[..., None]) + plate * hole[..., None]
        else:
            bg = plate.copy()
        _, alpha = chroma_alpha(resized[i], args.key_minus, args.key_range, args.choke, args.blur)
        fg = despill(resized[i], args.despill)
        a = alpha.copy()
        a[prot[:, args.x : args.x + cw]] = 0
        region = bg[:, args.x : args.x + cw]
        bg[:, args.x : args.x + cw] = region * (1.0 - a[..., None]) + fg * a[..., None]
        out_frames.append(bg)

    out = Path(args.output)
    write_video(out, out_frames, args.fps)
    print(f"wrote {out}  ({n} frames, {w}x{h} @ {args.fps} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
