#!/usr/bin/env python3
"""Pixel-difference check on a region: prints the frames where the region changes by more
than --thr (mean abs diff, 0-255) versus the previous frame. Use it to prove overlays,
screen events, text pops or light events change exactly at their planned frames.
With --expect, exit 1 unless each expected frame is a change frame (within --tol).

Example: pixel_diff.py final.mp4 --region 400,100,360,640 --start 0 --end 300 --expect 48,96
"""
import argparse, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import gray_frames
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("--region", help="x,y,w,h in source pixels (default: whole frame)")
ap.add_argument("--thr", type=float, default=3.0); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int)
ap.add_argument("--expect", default=""); ap.add_argument("--tol", type=int, default=0)
ap.add_argument("--compare", help="second video: report per-frame mean abs diff between the two instead")
a = ap.parse_args()
g = gray_frames(a.video, region=a.region); end = a.end or len(g)
if a.compare:
    h = gray_frames(a.compare, region=a.region); n = min(len(g), len(h)); m = np.abs(g[:n] - h[:n]).mean((1, 2))
    print(f"frames {len(g)} vs {len(h)}; mean diff {m.mean():.2f}, max {m.max():.1f} at frame {int(m.argmax())}")
    ch = [i for i in range(a.start, min(end, n)) if m[i] > a.thr]; print("frames differing >", a.thr, ":", ch[:200]); sys.exit(0)
d = np.abs(np.diff(g, axis=0)).mean((1, 2))
ch = [i + 1 for i in range(max(0, a.start - 1), min(end, len(g)) - 1) if d[i] > a.thr]
print(f"change frames (>{a.thr}):", ", ".join(f"{c}({d[c-1]:.1f})" for c in ch))
if a.expect:
    miss = [e for e in map(int, a.expect.split(",")) if not any(abs(c - e) <= a.tol for c in ch)]
    print("missing:", miss); print("PASS" if not miss else "FAIL"); sys.exit(1 if miss else 0)
