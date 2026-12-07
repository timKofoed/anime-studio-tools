#!/usr/bin/env python3
"""List the voices on the account (premade ones included), search the shared library, or show credits.

    el_voices.py                       # voices on the account: id, name, labels
    el_voices.py --shared "calm older woman" --gender female
    el_voices.py --credits             # plan tier, used and limit
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from el_api import call, check

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--shared", metavar="QUERY", help="search the public Voice Library instead")
ap.add_argument("--gender"); ap.add_argument("--page-size", type=int, default=20)
ap.add_argument("--credits", action="store_true")
a = ap.parse_args()
if a.credits:
    s = check(call("GET", "/v1/user/subscription")).json()
    print({k: s.get(k) for k in ("tier", "character_count", "character_limit", "next_character_count_reset_unix")})
elif a.shared is not None:
    p = {"search": a.shared, "page_size": a.page_size, "sort": "usage_character_count_1y"}
    if a.gender: p["gender"] = a.gender
    for v in check(call("GET", "/v1/shared-voices", params=p)).json().get("voices", []):
        print(f"{v.get('voice_id')}  {v.get('name')!r:28} {v.get('gender')}/{v.get('age')}/{v.get('accent')}  "
              f"use={v.get('use_case')} free_users_allowed={v.get('free_users_allowed')}")
    print("Shared voices usually have to be added to your library (website: Voice Library -> Add) before TTS can use them.")
else:
    for v in check(call("GET", "/v1/voices")).json().get("voices", []):
        lab = v.get("labels") or {}
        print(f"{v['voice_id']}  {v['name']!r:34} {v.get('category')}  "
              + " ".join(f"{k}={lab[k]}" for k in ("gender", "age", "accent", "descriptive", "use_case") if lab.get(k)))
