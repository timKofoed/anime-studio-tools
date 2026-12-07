#!/usr/bin/env python3
"""Word timestamps and phrase spans (words closer than --gap joined) for a clip or a voice line.

    phrase_spans.py shots/s3.mp4 lines/line1.wav --json work/spans.json
Use it twice per dialogue shot: on the generated clip (where the generator's own voice moves the mouth)
and on the new voice line. Pair the phrases 1:1 for warp_lipsync.py; if Whisper misses words in the clip,
use the --energy phrase list (loudness based) or read the mouth with mouth_motion.py.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audiolib import load, whisper_words, group_phrases, energy_phrases

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("files", nargs="+"); ap.add_argument("--gap", type=float, default=0.25)
ap.add_argument("--model", default="small"); ap.add_argument("--language", default="en")
ap.add_argument("--json", help="write {file: {words, phrases, energy}} here")
a = ap.parse_args()
res = {}
for f in a.files:
    x = load(f); words = whisper_words(x, a.model, a.language)
    ph = group_phrases(words, a.gap); en = energy_phrases(x)
    res[f] = {"duration": round(len(x) / 16000, 2), "words": words, "phrases": ph, "energy": en}
    print(f"== {f} ({len(x)/16000:.2f}s)")
    print("  words:  " + " ".join(f"{w['w']}@{w['s']:.2f}-{w['e']:.2f}" for w in words))
    print("  phrases: " + "; ".join(f"[{p['s']:.2f},{p['e']:.2f}] {p['text']}" for p in ph))
    print("  energy:  " + " ".join(f"[{s:.2f},{e:.2f}]" for s, e in en))
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
