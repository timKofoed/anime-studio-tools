#!/usr/bin/env python3
"""Extend a static-camera plate to any length by ping-pong looping (forward, reverse, ...).
Only for shots with no directional motion (rain, walking, smoke would visibly reverse).
--start shifts the in-point so repeated uses of the same plate don't line up.

Example: ping_pong_extend.py phone.mp4 -o phone15.mp4 --frames 360 --start 90
"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import read_frames, Writer
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("plate"); ap.add_argument("-o", "--out", required=True); ap.add_argument("--frames", type=int, required=True)
ap.add_argument("--start", type=int, default=0); ap.add_argument("--fps", type=float, default=24)
a = ap.parse_args()
fr = read_frames(a.plate); L = len(fr); P = 2 * (L - 1)
idx = lambda j: (lambda k: k if k < L else P - k)((j + a.start) % P)
W = Writer(a.out, fr[0].shape[1], fr[0].shape[0], a.fps)
for j in range(a.frames): W.write(fr[idx(j)])
print(f"{a.out}: {W.close()} frames from {L}-frame plate (ping-pong, start {a.start})")
