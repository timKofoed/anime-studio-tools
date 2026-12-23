#!/usr/bin/env python3
"""Composite clean temporary guide-lines and guide-arrows onto a composition/reference image to test or communicate
eye-line contact (or target gaze) to an image/video generator.

    make_gaze_guide.py --image layout.png --out layout_gaze_guide.png --left 0.36,0.34 --right 0.64,0.38
    make_gaze_guide.py --size 1280x720 --out guide_canvas.png --left 0.36,0.36 --right 0.64,0.36 --label "MUTUAL EYE CONTACT"
"""
import argparse, os, sys
import cv2
import numpy as np


def parse_pt(s, W, H):
    x, y = [float(v) for v in s.split(",")]
    return (int(round(x * W if x <= 1.01 else x)), int(round(y * H if y <= 1.01 else y)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image", default=None, help="base layout/reference image (omit to draw on a neutral canvas)")
    ap.add_argument("--size", default="1280x720", help="canvas WxH if --image is omitted")
    ap.add_argument("--left", required=True, help="left character eye point x,y (normalized 0..1 or pixels)")
    ap.add_argument("--right", required=True, help="right character eye point x,y (normalized 0..1 or pixels)")
    ap.add_argument("--label", default="DIRECT MUTUAL EYE CONTACT", help="short guide label")
    ap.add_argument("--out", required=True, help="output PNG path")
    a = ap.parse_args()

    if a.image:
        im = cv2.imread(a.image)
        if im is None:
            sys.exit(f"cannot open image: {a.image}")
    else:
        W, H = [int(x) for x in a.size.lower().split("x")]
        im = np.full((H, W, 3), (28, 28, 36), dtype=np.uint8)

    H, W = im.shape[:2]
    p1 = parse_pt(a.left, W, H)
    p2 = parse_pt(a.right, W, H)

    # Subtle translucent eye-contact band + double-headed bright cyan/yellow guide arrows between eyes
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    q1 = (int(p1[0] + 0.12 * dx), int(p1[1] + 0.12 * dy))
    q2 = (int(p1[0] + 0.88 * dx), int(p1[1] + 0.88 * dy))
    cv2.circle(im, p1, 12, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.circle(im, p2, 12, (0, 255, 255), 2, cv2.LINE_AA)
    cv2.arrowedLine(im, q1, q2, (0, 255, 140), 3, cv2.LINE_AA, tipLength=0.08)
    cv2.arrowedLine(im, q2, q1, (0, 255, 140), 3, cv2.LINE_AA, tipLength=0.08)
    if a.label:
        mid = ((p1[0] + p2[0]) // 2 - 110, min(p1[1], p2[1]) - 18)
        cv2.putText(im, a.label, (max(10, mid[0]), max(26, mid[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    cv2.imwrite(a.out, im)
    print(f"MAKE_GAZE_GUIDE OK: {p1} <-> {p2} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
