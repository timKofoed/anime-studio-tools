#!/usr/bin/env python3
"""Ultra-slow, perfectly steady camera move over an (almost) static plate.

Applies a float warpAffine per frame (bicubic, never integer crops):
  zoom --zoom about the centre, constant pan of --speed px/frame along --direction,
  optional extra zoom drift (--zoom-end), starting from --start-offset px.
Drift cancellation (--cancel-drift): measures the plate's own horizontal motion with
optical flow, integrates it, smooths it (Gaussian sigma --drift-sigma frames) separately
per piece (pieces split at --joins frame indices, so a jump at a join is removed as a step
instead of being smeared), and subtracts it so only the synthetic move remains.
Brightness matching (--match-brightness): per-frame gain = smoothed luma / luma, which
removes small exposure pops at the joins.
Verify the result with measure_motion.py.

Example: subpixel_pan.py plate.mp4 -o pan.mp4 --speed 0.2 --zoom 1.12 --start-offset 34 \
         --cancel-drift --joins 144,288 --match-brightness --frames 336
"""
import argparse, sys, os, numpy as np, cv2
from scipy.ndimage import gaussian_filter1d as g1
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import read_frames, Writer, flow_dx
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("plate"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--size", default="848x480"); ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--frames", type=int); ap.add_argument("--speed", type=float, default=0.2, help="px/frame in output pixels")
ap.add_argument("--direction", choices=["right", "left", "up", "down"], default="right",
                help="camera direction; 'right' moves content left (negative dx)")
ap.add_argument("--zoom", type=float, default=1.12); ap.add_argument("--zoom-end", type=float, help="linear zoom to this by the end")
ap.add_argument("--start-offset", type=float, default=0.0, help="px from centre along the pan axis at frame 0 (negative = opposite side)")
ap.add_argument("--cancel-drift", action="store_true"); ap.add_argument("--drift-sigma", type=float, default=5)
ap.add_argument("--joins", default="", help="frame indices where chained pieces meet (first frame of the new piece)")
ap.add_argument("--match-brightness", action="store_true"); ap.add_argument("--brightness-sigma", type=float, default=8)
ap.add_argument("--crf", type=int, default=16)
a = ap.parse_args()
W, H = map(int, a.size.split("x")); fr = read_frames(a.plate, (W, H), a.frames); n = len(fr)
if a.frames and n < a.frames: sys.exit(f"plate has only {n} frames")
horiz = a.direction in ("left", "right"); sign = -1 if a.direction in ("right", "down") else 1
drift = np.zeros(n)
if a.cancel_drift:
    dx, dy = flow_dx(iter(fr), (W, H)); d = dx if horiz else dy
    cum = np.concatenate([[0], np.cumsum(d)]); drift = cum.copy()
    cuts = [0] + sorted(int(j) for j in a.joins.split(",") if j) + [n]
    for s, e in zip(cuts[:-1], cuts[1:]):
        if e - s > 2: drift[s:e] = g1(cum[s:e], a.drift_sigma, mode="nearest")
    print(f"plate drift: total {cum[-1]:.2f}px, steps at joins: " +
          ", ".join(f"{j}:{d[j-1]:.2f}" for j in cuts[1:-1] if 0 < j <= len(d)))
gain = np.ones(n)
if a.match_brightness:
    Y = np.array([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).mean() for f in fr]); gain = g1(Y, a.brightness_sigma, mode="nearest") / Y
out = Writer(a.out, W, H, a.fps, a.crf)
for i, f in enumerate(fr):
    z = a.zoom if a.zoom_end is None else a.zoom + (a.zoom_end - a.zoom) * i / max(n - 1, 1)
    if z < 1.0: sys.exit("zoom must be >= 1 to avoid exposing edges")
    move = a.start_offset + sign * a.speed * i - z * drift[i]
    tx = -(W * (z - 1)) / 2 + (move if horiz else 0); ty = -(H * (z - 1)) / 2 + (0 if horiz else move)
    margin = (W if horiz else H) * (z - 1) / 2
    if abs(move) > margin: print(f"WARNING frame {i}: move {move:.1f}px exceeds zoom margin {margin:.1f}px (edges will reflect)")
    g = np.clip(f.astype(np.float32) * gain[i], 0, 255).astype(np.uint8) if a.match_brightness else f
    out.write(cv2.warpAffine(g, np.float32([[z, 0, tx], [0, z, ty]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT))
print(f"{a.out}: {out.close()} frames, speed {a.speed}px/frame {a.direction}, zoom {a.zoom}{'->'+str(a.zoom_end) if a.zoom_end else ''}")
