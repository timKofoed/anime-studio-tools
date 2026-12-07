#!/usr/bin/env python3
"""Audio sync check: cross-correlate the render's audio against the reference song section
(song starting at --song-start seconds) in several windows and report the lag in samples
and ms. A frame-exact mux gives lag 0 and correlation close to 1 (fades lower it).

Example: audio_sync.py final.mp4 song.m4a --song-start 28.583333 --windows 1,10,20
"""
import argparse, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import audio_mono
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("song"); ap.add_argument("--song-start", type=float, default=0.0)
ap.add_argument("--windows", default="1,5,10", help="window starts in seconds of the render")
ap.add_argument("--len", type=float, default=2.0); ap.add_argument("--max-lag-ms", type=float, default=200)
ap.add_argument("--sr", type=int, default=16000); ap.add_argument("--tol-ms", type=float, default=1.0)
a = ap.parse_args()
bad = False; L = int(a.max_lag_ms / 1000 * a.sr)
for w in [float(x) for x in a.windows.split(",")]:
    x = audio_mono(a.video, a.sr, w, a.len); m = audio_mono(a.song, a.sr, a.song_start + w - a.max_lag_ms / 1000, a.len + 2 * a.max_lag_ms / 1000)
    n = len(x); best, bl = -2, 0
    for lag in range(-L, L + 1):
        y = m[L + lag:L + lag + n]
        if len(y) < n: continue
        c = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        if c > best: best, bl = c, lag
    ms = bl / a.sr * 1000; ok = abs(ms) <= a.tol_ms; bad |= not ok
    print(f"window {w:.2f}s: lag {bl} samples ({ms:+.2f} ms) corr {best:.4f} {'OK' if ok else 'OFF'}")
print("PASS" if not bad else "FAIL"); sys.exit(1 if bad else 0)
