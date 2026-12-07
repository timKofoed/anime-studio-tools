#!/usr/bin/env python3
"""Phrase-anchored time-warp: retime a generated dialogue clip so the mouth moves when the NEW voice line speaks.

    warp_lipsync.py --clip shots/s3.mp4 --clip-spans "0.41-0.78,1.09-1.57" \
        --line-spans "0.05-0.57,1.52-2.54" --out work/s3_warp.mp4 --plan work/s3_plan.json

clip-spans: phrase spans of the generator's own speech in the clip (seconds, from phrase_spans.py).
line-spans: the matching phrase spans in the prepared voice line (prep_line.py output), same count and order.
The clip is sampled piecewise-linearly: before the first phrase at normal speed, each phrase and each gap
stretched to fit, then --tail seconds after the last phrase. --method chooses how a source time becomes a frame:
  nearest (default)  the closest ORIGINAL frame; slowed parts hold frames, like limited animation. Never invents
                     pixels, so no ghosting or morph smears on the mouth.
  blend              linear cross-fade of the two neighbouring original frames (smoother, slightly soft mouth).
  mci                ffmpeg motion interpolation to --hi-fps first (smooth, but it smears or tears a mouth that
                     opens/closes or has thin lines: measured artifacts at rate 0.7). The plan JSON gives "frames" (the shot length to use) and
"audio_offset" (place the voice line this many seconds after the shot starts). Drop the clip's own audio.
Rates far from 1.0 (below ~0.6 or above ~1.6) show as slow or fast motion; reshoot or re-voice instead.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import probe, Writer

def spans(s):
    out = []
    for part in s.split(","):
        a, b = part.split("-"); out.append((float(a), float(b)))
    return out

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--clip", required=True); ap.add_argument("--clip-spans", required=True)
ap.add_argument("--line-spans", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--plan"); ap.add_argument("--fps", type=int, default=24)
ap.add_argument("--hi-fps", type=int, default=96); ap.add_argument("--tail", type=float, default=0.6)
ap.add_argument("--crf", type=int, default=14)
ap.add_argument("--method", choices=["nearest", "blend", "mci"], default="nearest")
a = ap.parse_args()
g, e = spans(a.clip_spans), spans(a.line_spans)
if len(g) != len(e):
    sys.exit(f"need the same number of phrases: clip {len(g)} vs line {len(e)}")
if a.method == "mci":
    hi = os.path.splitext(a.out)[0] + f"_{a.hi_fps}.mp4"
    if not os.path.exists(hi):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.clip, "-an", "-vf",
                        f"minterpolate=fps={a.hi_fps}:mi_mode=mci:mc_mode=aobmc:vsbmc=1",
                        "-c:v", "libx264", "-crf", "14", "-preset", "fast", hi], check=True)
    src, rate = hi, a.hi_fps
else:
    src = a.clip; rate = probe(a.clip)["fps"]
info = probe(src); nsrc = info["frames"]; src_dur = nsrc / rate
A = g[0][0] - e[0][0]                    # line offset in the output so the first onsets coincide
if A < 0:
    sys.exit("the line's first phrase starts later than the clip's; trim the line (prep_line.py --pre) or pick another take")
ko, ks = [0.0], [0.0]
for (gs, ge), (es, ee) in zip(g, e):
    ko += [A + es, A + ee]; ks += [gs, ge]
end = A + e[-1][1] + a.tail
ko.append(end); ks.append(min(ks[-1] + a.tail, src_dur - 1.0 / a.hi_fps))
nout = int(round(end * a.fps)); t = np.arange(nout) / a.fps
pos = np.clip(np.interp(t, ko, ks) * rate, 0, nsrc - 1)       # fractional source frame per output frame
cap = cv2.VideoCapture(src); cur = -1; fa = fb = None          # fa = frame cur-1, fb = frame cur
def get(i):
    global cur, fa, fb
    while cur < i:
        ok, f = cap.read()
        if not ok: break
        fa, fb = fb, f; cur += 1
    return fb if fa is None else fb
w = Writer(a.out, info["width"], info["height"], a.fps, a.crf)
for p in pos:                             # pos is non-decreasing: stream, never hold the clip in memory
    if a.method == "blend":
        lo = int(np.floor(p)); fr = p - lo
        get(min(lo + 1, nsrc - 1))        # now fb = frame lo+1 (or last), fa = frame lo
        if cur == lo + 1 and fr > 0.02 and fa is not None:
            w.write(cv2.addWeighted(fa, 1 - fr, fb, fr, 0))
        else:
            w.write(fb if fr > 0.5 or fa is None else fa)
    else:
        w.write(get(int(round(p))))
w.close()
rates = [round((ks[i + 1] - ks[i]) / (ko[i + 1] - ko[i]), 2) for i in range(len(ko) - 1)]
plan = {"method": a.method, "clip": a.clip, "out": a.out, "frames": nout, "duration": round(nout / a.fps, 3),
        "audio_offset": round(A, 3), "knots_out": [round(x, 3) for x in ko], "knots_src": [round(x, 3) for x in ks],
        "rates": rates, "src_used_end": round(ks[-1], 3), "src_duration": round(src_dur, 3)}
if a.plan: json.dump(plan, open(a.plan, "w"), indent=1)
print(json.dumps(plan))
bad = [r for r in rates if r < 0.6 or r > 1.6]
if bad: print(f"WARNING: rates {bad} will read as slow/fast motion", file=sys.stderr)
