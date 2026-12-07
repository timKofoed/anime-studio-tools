#!/usr/bin/env python3
"""Trim a chosen take to its speech (plus small pads) and loudness-normalise it to a 48 kHz stereo WAV.

    prep_line.py takes/l1_a.mp3 lines/line1.wav [--lufs -18] [--tp -1.5] [--pre 0.05] [--post 0.15]
The speech then starts at --pre seconds in the WAV; phrase spans for warping are measured on this file.
"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audiolib import load, speech_span

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--lufs", type=float, default=-18.0); ap.add_argument("--tp", type=float, default=-1.5)
ap.add_argument("--pre", type=float, default=0.05); ap.add_argument("--post", type=float, default=0.15)
a = ap.parse_args()
x = load(a.src); on, off, _ = speech_span(x)
if on is None: sys.exit("no speech found")
st = max(0.0, on - a.pre); en = min(len(x) / 16000, off + a.post)
os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
flt = f"atrim={st:.3f}:{en:.3f},asetpts=PTS-STARTPTS"
# two-pass loudnorm for an accurate target
p = subprocess.run(["ffmpeg", "-v", "info", "-y", "-i", a.src, "-af", f"{flt},loudnorm=I={a.lufs}:TP={a.tp}:LRA=11:print_format=json", "-f", "null", "-"],
                   capture_output=True, text=True, check=True)
m = json.loads(p.stderr[p.stderr.rindex("{"): p.stderr.rindex("}") + 1])
ln = (f"loudnorm=I={a.lufs}:TP={a.tp}:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
      f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:offset={m['target_offset']}:linear=true")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.src, "-af", f"{flt},{ln},aresample=48000", "-ac", "2", "-c:a", "pcm_s16le", a.dst], check=True)
print(f"{a.dst}: kept {st:.2f}-{en:.2f}s of {a.src} ({en - st:.2f}s), speech starts at {on - st:.2f}s, target {a.lufs} LUFS")
