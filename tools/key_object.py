#!/usr/bin/env python3
"""Chroma-key an object filmed/generated on a flat green or magenta background into RGBA.

Video models cannot output alpha, so ask for "one flat uniform pure green (#00FF00)
background" (or magenta #FF00FF when the object itself is green). The key colour is
taken from the border pixels unless --key is given. Soft matte between --tol and
--tol+--soft (chroma distance in YCrCb), despill, and a small choke.

    # one still -> sprite cut-out, trimmed to the object
    python key_object.py arrow_green.png --out arrow.png --trim
    # a generated clip -> RGBA frames (frame_0000.png ...), scaled to the shot canvas
    python key_object.py arrow_anim.mp4 --out layer_dir --fit 1280x720
"""
import argparse
import os
import sys

import cv2
import numpy as np


def key_color(img):
    b = np.concatenate([img[:6].reshape(-1, 3), img[-6:].reshape(-1, 3),
                        img[:, :6].reshape(-1, 3), img[:, -6:].reshape(-1, 3)])
    return np.median(b, axis=0)


def key_frame(img, key, tol=28.0, soft=30.0, choke=1):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    kc = cv2.cvtColor(np.uint8([[key]]), cv2.COLOR_BGR2YCrCb).astype(np.float32)[0, 0]
    d = np.linalg.norm(ycc[..., 1:] - kc[1:], axis=2)
    a = np.clip((d - tol) / max(soft, 1e-6), 0, 1)
    if choke > 0:
        a = cv2.erode(a, np.ones((2 * choke + 1, 2 * choke + 1), np.uint8))
    a = cv2.GaussianBlur(a, (3, 3), 0)
    out = img.astype(np.float32)
    kb, kg, kr = key
    if kg > max(kr, kb):  # green screen: clamp green to max(r, b)
        out[..., 1] = np.minimum(out[..., 1], np.maximum(out[..., 0], out[..., 2]))
    elif kr > kg and kb > kg:  # magenta: clamp r and b to g-ish
        m = out[..., 1] + 0.5 * np.abs(out[..., 2] - out[..., 0])
        out[..., 0] = np.minimum(out[..., 0], m)
        out[..., 2] = np.minimum(out[..., 2], m)
    rgba = np.dstack([np.clip(out, 0, 255).astype(np.uint8), (a * 255).astype(np.uint8)])
    return rgba


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="image or video on a flat chroma background")
    ap.add_argument("--out", required=True, help="PNG (for an image) or a directory (for a video)")
    ap.add_argument("--key", help="key colour as R,G,B (default: median of the border)")
    ap.add_argument("--tol", type=float, default=28.0, help="chroma distance treated as background")
    ap.add_argument("--soft", type=float, default=30.0, help="soft edge width above --tol")
    ap.add_argument("--choke", type=int, default=1, help="erode the matte by N px")
    ap.add_argument("--trim", action="store_true", help="image only: crop to the object's bounding box")
    ap.add_argument("--fit", help="video only: resize frames to WxH (the shot canvas)")
    a = ap.parse_args()

    key = None
    if a.key:
        r, g, b = [float(v) for v in a.key.split(",")]
        key = np.array([b, g, r])
    img = cv2.imread(a.src, cv2.IMREAD_COLOR)
    if img is not None:
        k = key if key is not None else key_color(img)
        rgba = key_frame(img, k, a.tol, a.soft, a.choke)
        if a.trim:
            ys, xs = np.nonzero(rgba[..., 3] > 8)
            if len(xs) == 0:
                print("no object found after keying", file=sys.stderr)
                return 1
            rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        cv2.imwrite(a.out, rgba)
        print(f"key BGR={np.round(k).astype(int).tolist()} -> {a.out} {rgba.shape[1]}x{rgba.shape[0]}")
        return 0
    cap = cv2.VideoCapture(a.src)
    os.makedirs(a.out, exist_ok=True)
    n, k = 0, key
    size = tuple(int(v) for v in a.fit.split("x")) if a.fit else None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if size and (f.shape[1], f.shape[0]) != size:
            f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        if k is None:
            k = key_color(f)
        cv2.imwrite(os.path.join(a.out, f"frame_{n:04d}.png"), key_frame(f, k, a.tol, a.soft, a.choke))
        n += 1
    if n == 0:
        print(f"could not read {a.src}", file=sys.stderr)
        return 1
    print(f"key BGR={np.round(k).astype(int).tolist()} -> {a.out}/frame_0000..{n - 1:04d}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
