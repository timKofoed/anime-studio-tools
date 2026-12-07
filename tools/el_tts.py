#!/usr/bin/env python3
"""Text to speech with ElevenLabs (one take per call). Prints the billed credits from the character-cost header.

    el_tts.py --voice VOICE_ID --text "[quietly] Is it... finally?" --out takes/l1_a.mp3
    el_tts.py --voice VOICE_ID --text-file line1.txt --stability 0.5 --out takes/l1_c.mp3 --log takes/log.jsonl

Audio tags ([whispers], [short pause], [sighs] ...) work on eleven_v4 / eleven_v3 and are not spoken.
Stability 0.0 = expressive (follows tags best), 0.5 = natural, 1.0 = robust. Make 2-3 takes and pick by ear and by QA.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from el_api import call, check, log

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--voice", required=True, help="voice_id (list them with el_voices.py)")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--text"); g.add_argument("--text-file")
ap.add_argument("--model", default="eleven_v4")
ap.add_argument("--stability", type=float, default=0.0)
ap.add_argument("--similarity", type=float, default=0.75)
ap.add_argument("--format", default="mp3_44100_128")
ap.add_argument("--out", required=True)
ap.add_argument("--log", help="append a JSON line (voice, model, text, cost) here")
a = ap.parse_args()
text = a.text if a.text is not None else open(a.text_file, encoding="utf-8").read().strip()
body = {"text": text, "model_id": a.model,
        "voice_settings": {"stability": a.stability, "similarity_boost": a.similarity}}
r = check(call("POST", f"/v1/text-to-speech/{a.voice}", params={"output_format": a.format}, json=body))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "wb").write(r.content)
cost = r.headers.get("character-cost")
log(a.log, {"out": a.out, "voice": a.voice, "model": a.model, "stability": a.stability, "text": text,
            "chars": len(text), "cost": cost})
print(f"{a.out}  chars={len(text)}  credits={cost}  bytes={len(r.content)}")
