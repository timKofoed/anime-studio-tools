#!/usr/bin/env python3
"""Check a render: exact decoded frame count, fps, durations, audio start, and the
luma (YAVG, 0-255 full range of the gray decode) of the first/last frames.

Exit code 1 if any --expect-* check fails.
Example: frame_check.py final.mp4 --expect-frames 768 --expect-fps 24 --black-last
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import probe, gray_frames
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("--expect-frames", type=int); ap.add_argument("--expect-fps", type=float)
ap.add_argument("--black-last", action="store_true", help="require last frame mean luma <= --black-thr")
ap.add_argument("--black-thr", type=float, default=2.0); ap.add_argument("--json", action="store_true")
a = ap.parse_args()
p = probe(a.video); g = gray_frames(a.video, 64, 36)
p["decoded_gray_frames"] = len(g); p["first_yavg"] = round(float(g[0].mean()), 2); p["last_yavg"] = round(float(g[-1].mean()), 2)
fails = []
if a.expect_frames is not None and p["frames"] != a.expect_frames: fails.append(f"frames {p['frames']} != {a.expect_frames}")
if a.expect_fps is not None and abs(p["fps"] - a.expect_fps) > 1e-6: fails.append(f"fps {p['fps_str']} != {a.expect_fps}")
if a.black_last and p["last_yavg"] > a.black_thr: fails.append(f"last frame luma {p['last_yavg']} > {a.black_thr}")
if p["audio"] and abs(p["audio"]["start"]) > 0.05: fails.append(f"audio starts at {p['audio']['start']}")
p["fails"] = fails
print(json.dumps(p, indent=1) if a.json else "\n".join(f"{k}: {v}" for k, v in p.items()))
print("PASS" if not fails else "FAIL"); sys.exit(1 if fails else 0)
