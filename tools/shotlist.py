#!/usr/bin/env python3
"""shotlist.json: the one project file every scripted step reads (validate it, fill prompts, list lines).

    shotlist.py validate shotlist.json                 # schema + files; JSON report; exit 1 on errors
    shotlist.py prompts  shotlist.json --out work/prompts.json [--md work/prompts.md]
    shotlist.py lines    shotlist.json --out work/lines.tsv     # id <TAB> speaker <TAB> text (for tts_batch.py)

Schema (paths relative to the shotlist file; full reference: docs/recipes/automation.md):
{ "title": "Episode 1", "fps": 24, "size": [1280, 720], "fade_in": 0.5, "fade_out": 1.5, "total_frames": null,
  "style": "anime cel-shaded TV look, soft rim light, 16:9",            # house style line, starts every prompt
  "characters": {"M": {"name": "Mara", "look": "woman in her thirties, short dark hair, green raincoat",
                       "sheet": "refs/mara_sheet.png", "cutout": "refs/crop_mara.png",
                       "voice": "<ElevenLabs voice id>", "model": "eleven_v3"}},
  "settings":   {"roof": {"look": "city rooftop garden at dusk", "sheet": "refs/roof.png", "ambience": "night"}},
  "ambience":   {"night": "work/bed_night.wav", "fire": {"kind": "fire"}},  # file, or make_ambient.py kind
  "lines":      {"L01": {"speaker": "M", "text": "[quietly pleased] They finally bloomed.", "wav": "lines/L01.wav"}},
  "sfx":        {"cues": "sfx/cues.json", "duck_db": 6},                 # optional
  "mix":        {"voice_gain_db": 4, "ambient_volume": 0.6, "limit": 0.84, "master_gain_db": -1.5},
  "shots": [ {"id": "S02", "kind": "dialogue", "clip": "shots/S02.mp4", "line": "L01", "characters": ["M"],
              "setting": "roof", "action": "she smiles at the first flowers", "camera": "medium close-up, slow push-in",
              "duration": 6, "frames": 120},
             {"id": "S12", "kind": "vo", "clip": "shots/S12.mp4", "line": "L06", "voice_offset": 1.5},
             {"id": "S33b", "kind": "vo", "clip": "shots/S33.mp4", "in": 84, "line": "L20"},
             {"id": "S07", "kind": "action", "clip": "shots/S07.mp4", "hold": false} ] }
kind: dialogue (speaker on screen: lip-synced by auto_lipsync.py), vo (voice-over, placed at voice_offset, default 0.5 s),
action (no line). frames: length in the cut (default: lip-sync plan, else the clip minus 2 frames). The last shot is
trimmed or kept so the cut has total_frames when that is set.
Line text may hold ElevenLabs audio tags in [brackets]; prompts and checks use the text without them.
"""
import argparse, json, os, re, sys

KINDS = ("dialogue", "vo", "action")
LOCOMOTION_MODES = ("run", "walk", "fly", "zero_g")
GAZE_MODES = ("mutual", "target", "camera")

def load(path):
    d = json.load(open(path)); d["_root"] = os.path.dirname(os.path.abspath(path)); return d

def rp(d, p):
    return p if (p is None or os.path.isabs(p)) else os.path.normpath(os.path.join(d["_root"], p))

def spoken(text):
    """Line text without [audio tags], collapsed spaces."""
    return re.sub(r"\s+", " ", re.sub(r"\[[^\]]*\]", " ", text or "")).strip()

def line_of(d, shot):
    lid = shot.get("line")
    return (lid, (d.get("lines") or {}).get(lid)) if lid else (None, None)

def validate(d, check_files=True):
    errs, warns = [], []
    if not d.get("shots"): errs.append("no shots")
    ids = [s.get("id") for s in d.get("shots", [])]
    for i in sorted({i for i in ids if ids.count(i) > 1}): errs.append(f"duplicate shot id {i}")
    chars, sets, lines = d.get("characters") or {}, d.get("settings") or {}, d.get("lines") or {}
    for k, ln in lines.items():
        if ln.get("speaker") not in chars: errs.append(f"line {k}: speaker {ln.get('speaker')!r} is not in characters")
        if not spoken(ln.get("text")): errs.append(f"line {k}: no text")
        if check_files and ln.get("wav") and not os.path.isfile(rp(d, ln["wav"])) and not chars.get(ln.get("speaker"), {}).get("voice"):
            errs.append(f"line {k}: wav missing and the speaker has no voice id to make it")
    for s in d.get("shots", []):
        sid = s.get("id", "?"); kind = s.get("kind", "action")
        if kind not in KINDS: errs.append(f"{sid}: kind {kind!r} not in {KINDS}")
        if kind in ("dialogue", "vo") and s.get("line") not in lines: errs.append(f"{sid}: line {s.get('line')!r} not in lines")
        if not s.get("clip"): warns.append(f"{sid}: no clip yet (generate it, then set clip)")
        elif check_files and not os.path.isfile(rp(d, s["clip"])): errs.append(f"{sid}: clip missing {s['clip']}")
        for c in s.get("characters", []):
            if c not in chars: errs.append(f"{sid}: character {c!r} not in characters")
        if s.get("setting") and s["setting"] not in sets: errs.append(f"{sid}: setting {s['setting']!r} not in settings")
        amb = s.get("ambience") or sets.get(s.get("setting"), {}).get("ambience")
        if amb and amb not in (d.get("ambience") or {}): errs.append(f"{sid}: ambience {amb!r} not in ambience")
        if s.get("frames") is not None and int(s["frames"]) <= 0: errs.append(f"{sid}: frames must be > 0")
        if s.get("locomotion") is not None:
            loc = s["locomotion"]
            lmode = loc if isinstance(loc, str) else (loc.get("mode") if isinstance(loc, dict) else None)
            if lmode not in LOCOMOTION_MODES:
                errs.append(f"{sid}: locomotion mode {lmode!r} not in {LOCOMOTION_MODES}")
        if s.get("gaze") is not None:
            gz = s["gaze"]
            gmode = gz if isinstance(gz, str) else (gz.get("mode") if isinstance(gz, dict) else None)
            if gmode not in GAZE_MODES:
                errs.append(f"{sid}: gaze mode {gmode!r} not in {GAZE_MODES}")
            elif gmode == "target" and not (isinstance(gz, dict) and gz.get("target")):
                errs.append(f"{sid}: gaze mode 'target' requires target [x, y]")
    if check_files:
        for k, c in chars.items():
            for f in ("sheet", "cutout"):
                if c.get(f) and not os.path.isfile(rp(d, c[f])): warns.append(f"character {k}: {f} missing {c[f]}")
    return errs, warns

def prompt_for(d, s):
    """Fill the GenerateVideo prompt from shot fields: style, setting, characters, action, camera, dialogue, length."""
    chars, sets = d.get("characters") or {}, d.get("settings") or {}
    parts = [d.get("style", "").strip().rstrip(".")]
    st = sets.get(s.get("setting")) or {}
    refs = [rp(d, chars[c]["sheet"]) for c in s.get("characters", []) if chars.get(c, {}).get("sheet")]
    img = {c: f" (<IMAGE_{i}>)" for i, c in enumerate(c for c in s.get("characters", []) if chars.get(c, {}).get("sheet"))}
    if st.get("look"): parts.append("Setting" + (f" (<IMAGE_{len(refs)}>)" if st.get("sheet") else "") + ": " + st["look"].rstrip("."))
    who = [f"{chars[c].get('name', c)}{img.get(c, '')}: {chars[c]['look'].rstrip('.')}" for c in s.get("characters", []) if chars.get(c, {}).get("look")]
    if who: parts.append("Characters (match the reference images exactly, same outfit throughout): " + "; ".join(who))
    if s.get("action"): parts.append(s["action"].strip().rstrip("."))
    lid, ln = line_of(d, s)
    if ln and s.get("kind") == "dialogue":
        nm = chars.get(ln["speaker"], {}).get("name", ln["speaker"])
        parts.append(f'{nm} speaks on camera, mouth clearly visible, saying: "{spoken(ln["text"])}"')
    elif ln and s.get("kind") == "vo":
        parts.append("No one speaks on screen; mouths closed")
    if s.get("camera"): parts.append("Camera: " + s["camera"].rstrip("."))
    if s.get("negative", d.get("negative")): parts.append("Avoid: " + s.get("negative", d.get("negative")).rstrip("."))
    if st.get("sheet"): refs.append(rp(d, st["sheet"]))
    return {"id": s["id"], "prompt": ". ".join(p for p in parts if p) + ".", "reference_image_paths": refs,
            "duration": s.get("duration", 6), "aspect_ratio": "16:9" if (d.get("size", [16, 9])[0] >= d.get("size", [16, 9])[1]) else "9:16"}

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("action", choices=["validate", "prompts", "lines"]); ap.add_argument("shotlist")
    ap.add_argument("--out"); ap.add_argument("--md"); ap.add_argument("--no-files", action="store_true", help="skip file existence checks")
    a = ap.parse_args(); d = load(a.shotlist)
    if a.action == "validate":
        errs, warns = validate(d, not a.no_files)
        rep = {"shotlist": a.shotlist, "ok": not errs, "errors": errs, "warnings": warns, "shots": len(d.get("shots", [])),
               "dialogue": sum(s.get("kind") == "dialogue" for s in d.get("shots", [])), "lines": len(d.get("lines") or {})}
        txt = json.dumps(rep, indent=1)
        if a.out: open(a.out, "w").write(txt + "\n")
        print(txt); print(f"SHOTLIST {'OK' if not errs else 'ERRORS'}: {len(errs)} error(s), {len(warns)} warning(s)")
        return 0 if not errs else 1
    if a.action == "prompts":
        rows = [prompt_for(d, s) for s in d["shots"] if not s.get("in")]   # split shots share their clip
        if a.out: json.dump({"prompts": rows}, open(a.out, "w"), indent=1)
        if a.md:
            open(a.md, "w").write("\n".join(f"## {r['id']} ({r['duration']} s)\n{r['prompt']}\n\nrefs: " + ", ".join(r["reference_image_paths"]) + "\n" for r in rows))
        print(f"wrote {len(rows)} prompt(s)" + (f" -> {a.out}" if a.out else ""))
        if not a.out: print(json.dumps(rows, indent=1))
        return 0
    if a.action == "lines":
        rows = [f"{k}\t{v['speaker']}\t{v['text']}" for k, v in sorted((d.get("lines") or {}).items())]
        if a.out: open(a.out, "w").write("\n".join(rows) + "\n")
        else: print("\n".join(rows))
        return 0

if __name__ == "__main__":
    sys.exit(main())
