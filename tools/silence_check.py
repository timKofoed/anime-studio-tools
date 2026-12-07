#!/usr/bin/env python3
"""Silence/level verification of a render's audio: ffmpeg silencedetect list, leading and
trailing silence, overall duration vs video, and RMS dBFS at chosen frames (e.g. to prove a
fade-out: RMS at the last frames must fall) or the dead-stop of a song (a gap must be quiet).

Example: silence_check.py final.mp4 --noise -35 --min 0.3 --rms-at 756,764,767 --fps 24
"""
import argparse, os, re, subprocess, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import audio_mono, probe
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("media"); ap.add_argument("--noise", type=float, default=-35, help="dB threshold")
ap.add_argument("--min", type=float, default=0.4, help="minimum silence length s")
ap.add_argument("--rms-at", default="", help="comma list of frames to report RMS dBFS (1-frame windows)")
ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--expect-silent", default="", help="ranges a-b (seconds) that must be silent; exit 1 otherwise")
a = ap.parse_args()
p = subprocess.run(["ffmpeg", "-i", a.media, "-vn", "-af", f"silencedetect=noise={a.noise}dB:d={a.min}", "-f", "null", "-"], capture_output=True, text=True)
ss = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", p.stderr)]; se = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", p.stderr)]
x = audio_mono(a.media, 48000); dur = len(x) / 48000
sil = [(s, se[i] if i < len(se) else dur) for i, s in enumerate(ss)]
print(f"audio duration {dur:.3f} s")
try:
    v = probe(a.media); print(f"video duration {v['video_duration']:.3f} s, frames {v['frames']} (diff {dur - v['video_duration']:+.3f} s)")
except Exception: pass
for s, e in sil: print(f"  silence {s:.3f} - {e:.3f} ({e - s:.3f} s)")
rms = lambda seg: 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
for f in [int(v) for v in a.rms_at.split(",") if v]:
    i0 = int(f / a.fps * 48000); i1 = int((f + 1) / a.fps * 48000); print(f"  frame {f}: RMS {rms(x[i0:i1]):.1f} dBFS")
bad = False
for r in [r for r in a.expect_silent.split(",") if r]:
    s0, s1 = map(float, r.split("-")); ok = any(s <= s0 + 0.02 and e >= s1 - 0.02 for s, e in sil); bad |= not ok
    print(f"  expect silent {s0}-{s1}: {'OK' if ok else 'NOT SILENT'}")
if a.expect_silent: print("PASS" if not bad else "FAIL"); sys.exit(1 if bad else 0)
