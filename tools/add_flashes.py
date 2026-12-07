#!/usr/bin/env python3
"""Add light flashes to a dark base plate using a multiplicative ratio map.

Each time in --peaks is when FULL light starts. The ramp up begins --up seconds earlier,
full light holds --hold seconds, then ramps down over --down seconds.
frame_out = frame * (1 + env(t) * (ratio - 1)).

Example: add_flashes.py base.mp4 ratio.npy -o room.mp4 --peaks 8,12 --start-frame 0 --frames 360
"""
import argparse, sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import iter_frames, Writer, envelope, parse_times
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("base"); ap.add_argument("ratio"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--peaks", required=True, help="comma list of full-light times, clip-relative seconds")
ap.add_argument("--up", type=float, default=0.2); ap.add_argument("--hold", type=float, default=1.0)
ap.add_argument("--down", type=float, default=0.2); ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--start-frame", type=int, default=0, help="in-point in the base plate (vary to avoid exact repeats)")
ap.add_argument("--frames", type=int, help="number of frames to output (default: rest of base)")
a = ap.parse_args()
R = np.load(a.ratio); peaks = parse_times(a.peaks); W = None; i = 0
for j, f in enumerate(iter_frames(a.base)):
    if j < a.start_frame: continue
    if a.frames is not None and i >= a.frames: break
    if R.shape[:2] != f.shape[:2]: R = cv2.resize(R, (f.shape[1], f.shape[0]))
    if W is None: W = Writer(a.out, f.shape[1], f.shape[0], a.fps)
    e = envelope(i / a.fps, peaks, a.up, a.hold, a.down)
    W.write(np.clip(f.astype(np.float32) * (1 + e * (R - 1)), 0, 255)); i += 1
n = W.close() if W else 0
if a.frames and n < a.frames: sys.exit(f"base too short: wrote {n} < {a.frames}")
print(f"{a.out}: {n} frames, peaks {peaks}")
