#!/usr/bin/env python3
"""Measure camera motion smoothness with optical flow (median LK feature displacement).

Prints mean / s.d. / min / max horizontal px per frame, a running-mean band, frames that
deviate from the mean by more than --step-thr (stepping / jumps), and the dx values
around each --joins frame index (where chained pieces meet).

Example: measure_motion.py pan.mp4 --joins 144,288 --save dx.npy
"""
import argparse, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import iter_frames, flow_dx
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("--joins", default="", help="comma list of frame indices of joins")
ap.add_argument("--window", type=int, default=12, help="running-mean window (frames)")
ap.add_argument("--step-thr", type=float, default=0.15, help="px deviation flagged as a step")
ap.add_argument("--save", help="save dx,dy arrays to .npz/.npy"); ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
dx, dy = flow_dx(iter_frames(a.video))
if a.save: np.save(a.save, dx) if a.save.endswith(".npy") else np.savez(a.save, dx=dx, dy=dy)
k = np.convolve(dx, np.ones(a.window) / a.window, "valid") if len(dx) >= a.window else dx
bad = np.where(np.abs(dx - dx.mean()) > a.step_thr)[0]
print(f"{a.video}: {len(dx)+1} frames")
print(f" dx px/frame: mean {dx.mean():.3f} sd {dx.std():.3f} min {dx.min():.3f} max {dx.max():.3f}  (dy mean {dy.mean():.3f})")
print(f" {a.window}-frame running mean: {k.min():.3f} .. {k.max():.3f}")
print(f" frames deviating > {a.step_thr}px: {len(bad)} {list(bad[:20])}")
for j in [int(x) for x in a.joins.split(",") if x]:
    print(f" around join {j}: " + " ".join(f"{v:.2f}" for v in dx[max(0, j-4):j+4]))
if a.verbose: print(" ".join(f"{v:.2f}" for v in dx))
