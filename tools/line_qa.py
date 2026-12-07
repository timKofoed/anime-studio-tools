#!/usr/bin/env python3
"""QA voice takes: length, speech span, peak, silent share, longest pause, and what Whisper hears.

    line_qa.py takes/l1_*.mp3 [--model small] [--language en]
Pick the take whose wording is right, has no clipped start/end and whose pauses suit the shot.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audiolib import load, speech_span, frame_db, whisper_words

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("files", nargs="+"); ap.add_argument("--model", default="small"); ap.add_argument("--language", default="en")
a = ap.parse_args()
for f in a.files:
    x = load(f); on, off, gap = speech_span(x)
    db, _ = frame_db(x); sil = float((db < -60).mean()); peak = 20 * np.log10(np.abs(x).max() + 1e-9)
    txt = " ".join(w["w"] for w in whisper_words(x, a.model, a.language))
    span = f"{on:.2f}-{off:.2f} ({off - on:.2f}s)" if on is not None else "none"
    print(f"{os.path.basename(f)}  dur={len(x)/16000:.2f}s speech={span} peak={peak:.1f}dBFS silent={sil:.2f} maxgap={gap:.2f}s | {txt}")
