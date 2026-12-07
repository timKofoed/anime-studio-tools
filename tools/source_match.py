#!/usr/bin/env python3
"""Source-frame matching: for every output frame of each segment, find which source frame
(in + k + offset, offset in -R..+R) it matches best. A correct edit gives offset 0 everywhere.
This catches one-frame slips and duplicated frames that contact sheets never show
(HyperFrames seconds-rounding bug: 5 of 14 cuts showed in+k-1 with a duplicate first frame).

Segments JSON: [{"start": 62, "frames": 29, "src": "clips/a.mp4", "in": 14}, ...]
  start = first output frame, in = source in-point (frames). "src" is relative to the JSON file.
Optional: "skip": [[456, 458], ...] output frame ranges [a, b) to ignore (flashes, overlays).
Compare on a region without text with --region x,y,w,h (source pixels of BOTH files; same size assumed).

Example: source_match.py final.mp4 segments.json --range 3
"""
import argparse, json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import gray_frames
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("segments"); ap.add_argument("--range", type=int, default=3)
ap.add_argument("--skip", default="", help="extra skip ranges a-b,c-d (output frames, end exclusive)")
ap.add_argument("--dup-thr", type=float, default=0.05, help="mean diff below which consecutive frames count as duplicates")
ap.add_argument("--region"); ap.add_argument("--json", action="store_true")
a = ap.parse_args()
J = json.load(open(a.segments)); segs = J["segments"] if isinstance(J, dict) else J
skip = [tuple(x) for x in (J.get("skip", []) if isinstance(J, dict) else [])]
skip += [tuple(int(v) for v in r.split("-")) for r in a.skip.split(",") if r]
base = os.path.dirname(os.path.abspath(a.segments))
out = gray_frames(a.video, region=a.region); rep = {}; bad = False; cache = {}
for s in segs:
    src = os.path.join(base, s["src"]); S = cache.get(src)
    if S is None: S = cache[src] = gray_frames(src, region=a.region)
    offs = []
    for k in range(s["frames"]):
        f = s["start"] + k
        if f >= len(out) or any(x <= f < y for x, y in skip): continue
        e = [np.abs(out[f] - S[j]).mean() if 0 <= j < len(S) else 1e9 for j in range(s["in"] + k - a.range, s["in"] + k + a.range + 1)]
        offs.append(int(np.argmin(e)) - a.range)
    dups = sum(1 for k in range(1, s["frames"]) if s["start"] + k < len(out) and np.abs(out[s["start"] + k] - out[s["start"] + k - 1]).mean() < a.dup_thr)
    cnt = {o: offs.count(o) for o in sorted(set(offs))}; ok = set(offs) <= {0} and dups == 0; bad |= not ok
    rep[f"{s['start']}:{s['src']}"] = dict(offset_counts=cnt, dup_frames=dups, ok=ok)
if a.json: print(json.dumps(rep, indent=1))
else:
    for k, v in rep.items(): print(f"{'OK ' if v['ok'] else 'BAD'} {k}: offsets {v['offset_counts']} dups {v['dup_frames']}")
print("PASS" if not bad else "FAIL"); sys.exit(1 if bad else 0)
