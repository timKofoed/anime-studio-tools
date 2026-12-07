#!/usr/bin/env python3
"""Sound effect or ambience with ElevenLabs (eleven_text_to_sound_v2). With --duration the cost is about 10 credits/s.

    el_sfx.py --prompt "rooftop at dusk, distant city traffic hum, light wind, ambience" --duration 20 --loop --out sfx/bed.mp3
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from el_api import call, check, log

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--prompt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--duration", type=float, help="0.5-30 s; omit for auto (flat cost)")
ap.add_argument("--influence", type=float, default=0.6, help="prompt_influence 0-1")
ap.add_argument("--loop", action="store_true"); ap.add_argument("--log")
a = ap.parse_args()
body = {"text": a.prompt, "prompt_influence": a.influence, "model_id": "eleven_text_to_sound_v2"}
if a.duration: body["duration_seconds"] = a.duration
if a.loop: body["loop"] = True
r = check(call("POST", "/v1/sound-generation", json=body))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
open(a.out, "wb").write(r.content)
log(a.log, {"out": a.out, "prompt": a.prompt, "duration": a.duration, "cost": r.headers.get("character-cost")})
print(f"{a.out}  credits={r.headers.get('character-cost')}")
