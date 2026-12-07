#!/usr/bin/env python3
"""Mouth-motion curve in a box: when does the mouth move? Cross-checks the clip's speech spans.

    mouth_motion.py shots/s3.mp4 --box 560,290,700,370 [--step 0.25]
Prints the onset estimate and a coarse motion curve. Pick the box on frame 0 (it must contain the mouth all clip long).
"""
import argparse
import numpy as np, cv2

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("clip"); ap.add_argument("--box", required=True, help="x0,y0,x1,y1")
ap.add_argument("--step", type=float, default=0.25)
a = ap.parse_args()
x0, y0, x1, y1 = [int(v) for v in a.box.split(",")]
cap = cv2.VideoCapture(a.clip); fps = cap.get(cv2.CAP_PROP_FPS) or 24; prev = None; m = []
while True:
    ok, f = cap.read()
    if not ok: break
    gimg = cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    m.append(0.0 if prev is None else float(np.abs(gimg - prev).mean())); prev = gimg
m = np.convolve(np.array(m), np.ones(3) / 3, "same")
thr = max(np.median(m[1:6]) * 1.8, np.percentile(m, 30) * 1.5)
on = int(np.argmax(m[2:] > thr)) + 2
k = max(1, int(round(a.step * fps)))
print(f"onset ~{on / fps:.2f}s; motion per {a.step}s: " + " ".join(f"{v:.1f}" for v in m[::k]))
