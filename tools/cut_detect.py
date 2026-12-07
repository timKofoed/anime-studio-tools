#!/usr/bin/env python3
"""Detect hard cuts as frames whose mean absolute luma difference to the previous frame
exceeds --thr (0-255, on a 320x180 gray decode). Optionally compare against the planned
cut frames (--expect) with a tolerance in frames; exit 1 on a missing or extra cut.

Example: cut_detect.py final.mp4 --expect 62,91,137 --tol 0
Note: soft dissolves and flashes are not "cuts"; a white flash shows as two cuts (in, out).
"""
import argparse, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import gray_frames
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("--thr", type=float, default=25.0)
ap.add_argument("--expect", default="", help="comma list of planned cut frames (first frame of the new shot)")
ap.add_argument("--tol", type=int, default=0); ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--allow-extra", action="store_true", help="don't fail on detected cuts that weren't planned")
a = ap.parse_args()
g = gray_frames(a.video); d = np.abs(np.diff(g, axis=0)).mean((1, 2))
cuts = [i + 1 for i in range(len(d)) if d[i] > a.thr]
print(f"{a.video}: {len(g)} frames, {len(cuts)} cuts (thr {a.thr})")
for c in cuts: print(f"  cut at frame {c} ({c / a.fps:.3f} s) diff {d[c-1]:.1f}")
if a.expect:
    exp = [int(x) for x in a.expect.split(",") if x]
    miss = [e for e in exp if not any(abs(c - e) <= a.tol for c in cuts)]
    extra = [c for c in cuts if not any(abs(c - e) <= a.tol for e in exp)]
    print("missing:", miss, "extra:", extra)
    ok = not miss and (a.allow_extra or not extra); print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
