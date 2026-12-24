#!/usr/bin/env python3
"""Make every missing voice line of a shotlist: ElevenLabs takes -> prep_line -> word check -> lines/<id>.wav.

    tts_batch.py --shotlist shotlist.json [--takes takes] [--only L03,L04] [--dry-run]

For each line in "lines" whose "wav" does not exist yet (existing WAVs are never touched or re-billed):
 1. takes/<id>_a.mp3 (stability 0.0) and, only if needed, takes/<id>_b.mp3 (stability 0.5) with el_tts.py, using the
    speaker's "voice" and "model" from "characters" (key from env ELEVENLABS_API_KEY; never printed). Costs go to takes/log.jsonl.
 2. prep_line.py to the line's "wav" (trim to speech, -18 LUFS, 48 kHz stereo).
 3. Word check: Whisper on the prepared line with 0.4 s of silence in front; every word of the spoken text must be
    heard (coverage >= 0.8), so a trim that cut a word (or a take that skipped one) is caught here, not in the cut.
    A take that fails falls through to the next take; prep_line is retried with a wider --pre/--post first.
Writes <takes>/tts_batch.json (per line: take used, coverage, heard, credits). Exit 1 if a line has no passing take.
--dry-run lists what would be made and the character count (ElevenLabs bills about 1 credit per character on v3/v4).
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable

def word_check(wav, text, model="small", language="en"):
    sys.path.insert(0, HERE); import transcribe_check as tc
    from pathlib import Path
    a = tc.load_audio(Path(wav)); a = np.concatenate([np.zeros(int(0.4 * 16000), a.dtype), a])
    segs = tc.transcribe(a, model, language); heard = " ".join(s["text"] for s in segs).strip()
    return tc.coverage(text, heard), heard

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--shotlist", required=True); ap.add_argument("--takes", default="takes"); ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--min-coverage", type=float, default=0.8)
    ap.add_argument("--language", default="en", help="Whisper language code or 'auto' (overridden by line/character/shotlist 'language')")
    a = ap.parse_args()
    sys.path.insert(0, HERE); import shotlist as SL
    d = SL.load(a.shotlist); only = set(x for x in a.only.split(",") if x); rows = []; bad = 0
    os.makedirs(a.takes, exist_ok=True); el = os.path.join(HERE, "el_tts.py")
    todo = [(k, v) for k, v in sorted((d.get("lines") or {}).items()) if (not only or k in only) and not os.path.isfile(SL.rp(d, v["wav"]))]
    if a.dry_run:
        n = sum(len(v["text"]) for _, v in todo)
        print(json.dumps({"to_make": [k for k, _ in todo], "characters": n, "max_characters_with_b_takes": 2 * n}, indent=1)); return 0
    for k, v in todo:
        ch = d["characters"][v["speaker"]]; text = SL.spoken(v["text"]); dst = SL.rp(d, v["wav"]); row = {"id": k, "ok": False, "tries": []}
        for tk, stab in (("a", 0.0), ("b", 0.5)):
            src = os.path.join(a.takes, f"{k}_{tk}.mp3")
            if not os.path.isfile(src):
                if not ch.get("voice"): row["tries"].append({"take": tk, "error": "speaker has no voice id"}); break
                r = subprocess.run([PY, el, "--voice", ch["voice"], "--model", ch.get("model", "eleven_v4"), "--text", v["text"], "--stability", str(stab),
                                    "--out", src, "--log", os.path.join(a.takes, "log.jsonl")], capture_output=True, text=True)
                if r.returncode: row["tries"].append({"take": tk, "error": (r.stderr or r.stdout)[-200:]}); continue
            for pre, post in ((0.05, 0.15), (0.25, 0.35)):
                r = subprocess.run([PY, os.path.join(HERE, "prep_line.py"), src, dst, "--pre", str(pre), "--post", str(post)], capture_output=True, text=True)
                if r.returncode: row["tries"].append({"take": tk, "error": r.stderr[-200:]}); break
                lang = v.get("language") or ch.get("language") or d.get("language") or a.language
                cov, heard = word_check(dst, text, language=lang); row["tries"].append({"take": tk, "pre": pre, "post": post, "coverage": round(cov, 2), "heard": heard})
                if cov >= a.min_coverage: row.update(ok=True, take=tk, coverage=round(cov, 2)); break
            if row["ok"]: break
        if not row["ok"]:
            bad += 1
            if os.path.isfile(dst): os.replace(dst, dst + ".failed.wav")
        rows.append(row); print(json.dumps(row), flush=True)
    json.dump({"made": rows, "skipped_existing": sorted(set(d.get("lines") or {}) - {k for k, _ in todo})}, open(os.path.join(a.takes, "tts_batch.json"), "w"), indent=1)
    print(f"TTS_BATCH {'OK' if not bad else 'FAIL'}: {len(rows) - bad}/{len(rows)} made, {len(d.get('lines') or {}) - len(todo)} already there")
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
