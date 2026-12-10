#!/usr/bin/env python3
"""Write the delivery note for a finished cut from files the pipeline already wrote (no judgement, no model).

  delivery_note.py --scene scene.json --qa renders/cut_qa.json --video renders/cut.mp4 --out renders/cut_delivery
                   [--shotlist shotlist.json] [--autofix scene_fixed.json.autofix.json] [--credits 'takes/*.jsonl' ...]
                   [--check-shots work/check_shots.json] [--check-refs work/check_refs.json]

Sections: file (frames, fps, size, duration, sha256-12), sound (LUFS, true peak, LRA from the gate), QA verdict per
check with every item still open (frame ranges and time codes), what qa_autofix changed, the shot map (shot -> cut
frames / time code -> source clip and in-point, line, voice offset), lines (speaker + text), SFX cues, and
ElevenLabs credits summed from every *.jsonl log given ("cost" fields). Writes <out>.md and <out>.json.
Exit 0 when the gate passed, 2 when items are open for review, 1 when the gate failed or an input is missing.
"""
import argparse, glob, hashlib, json, os, subprocess, sys

def tc(f, fps): s = f / fps; return f"{int(s // 60):02d}:{s % 60:06.3f}"

def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_packets:format=duration", "-of", "json", p], capture_output=True, text=True)
    j = json.loads(r.stdout or "{}"); s = (j.get("streams") or [{}])[0]; n, dn = (s.get("r_frame_rate") or "0/1").split("/")
    return {"width": s.get("width"), "height": s.get("height"), "fps": round(int(n) / max(1, int(dn)), 3),
            "frames": int(s.get("nb_read_packets") or 0), "duration_s": round(float((j.get("format") or {}).get("duration") or 0), 3)}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--qa", required=True); ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--shotlist"); ap.add_argument("--autofix")
    ap.add_argument("--credits", action="append", default=[], help="glob of jsonl cost logs (repeatable)")
    ap.add_argument("--check-shots"); ap.add_argument("--check-refs")
    a = ap.parse_args()
    for p in (a.scene, a.qa, a.video):
        if not os.path.isfile(p): print(f"missing {p}", file=sys.stderr); sys.exit(1)
    sc = json.load(open(a.scene)); qa = json.load(open(a.qa)); fps = int(sc.get("fps", 24)); sl = json.load(open(a.shotlist)) if a.shotlist else {}
    v = probe(a.video); v["sha256_12"] = hashlib.sha256(open(a.video, "rb").read()).hexdigest()[:12]
    C = qa.get("checks", {}); lm = C.get("loudness", {}).get("metrics", {})
    t = 0; shots = []
    for s in sc["shots"]:
        n = int(s["frames"]); line = None
        for x in sl.get("shots", []):
            if x.get("id") == s["id"]: line = x.get("line")
        shots.append({"id": s["id"], "f0": t, "f1": t + n - 1, "tc": f"{tc(t, fps)}-{tc(t + n, fps)}", "src": s.get("src"), "in": s.get("in", 0),
                      "line": line or s.get("line"), "voice_offset": (s.get("voice") or {}).get("offset"), "vo": bool(s.get("vo"))}); t += n
    open_items = [{"check": k, **i} for k, ch in C.items() for i in ch.get("items", []) if ch.get("status") != "pass" or i.get("severity") in ("review", "fail")]
    credits = []; total = 0
    for g in a.credits:
        for p in sorted(glob.glob(g)):
            for ln in open(p):
                try: r = json.loads(ln); c = int(r.get("cost") or 0)
                except (ValueError, TypeError): continue
                total += c; credits.append({"log": os.path.basename(p), "what": r.get("out") or r.get("id"), "cost": c})
    fixes = json.load(open(a.autofix)).get("applied", []) if a.autofix and os.path.isfile(a.autofix) else []
    pre = {}
    for k, p in (("check_shots", a.check_shots), ("check_refs", a.check_refs)):
        if p and os.path.isfile(p): pre[k] = json.load(open(p)).get("overall")
    cues = []
    sf = sc.get("sfx") or {}
    if sf.get("cues"):
        cp = sf["cues"] if os.path.isabs(sf["cues"]) else os.path.join(os.path.dirname(os.path.abspath(a.scene)), sf["cues"])
        if os.path.isfile(cp): cues = [{k: c.get(k) for k in ("id", "shot", "frame", "t", "layer", "prompt")} for c in json.load(open(cp)).get("cues", [])]
    overall = qa.get("overall", "fail")
    rep = {"title": sl.get("title") or sc.get("title"), "video": a.video, "file": v, "qa_overall": overall, "sound": lm, "preflight": pre,
           "checks": {k: ch.get("status") for k, ch in C.items()}, "open_items": open_items, "autofix": fixes, "shots": shots,
           "lines": sl.get("lines", {}), "sfx_cues": cues, "credits_total": total, "credits": credits}
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=str)
    L = [f"# Delivery note: {rep['title'] or os.path.basename(a.video)}", "",
         f"- File: `{a.video}` - {v['frames']} frames @ {v['fps']} fps, {v['width']}x{v['height']}, {v['duration_s']} s, sha256 {v['sha256_12']}",
         f"- Sound: {lm.get('lufs')} LUFS, true peak {lm.get('true_peak_dbtp')} dBTP, LRA {lm.get('lra')} LU",
         f"- QA gate: **{overall.upper()}** (" + ", ".join(f"{k} {s}" for k, s in rep["checks"].items()) + ")"]
    if pre: L.append("- Pre-flight: " + ", ".join(f"{k} {s}" for k, s in pre.items()))
    L.append(f"- ElevenLabs credits in the logs: {total}" if credits else "- ElevenLabs credits: no cost logs given")
    L += ["", "## Open items", ""] + ([f"- [{i['check']}] frames {i['start_frame']}-{i['end_frame']} ({tc(i['start_frame'], fps)}): {i['reason']}" for i in open_items] or ["- none"])
    if fixes: L += ["", "## Auto-fixes applied", ""] + [f"- {x['fix']} (for: {x['for']})" for x in fixes]
    L += ["", "## Shot map", "", "| shot | frames | time | source | in | line | voice offset |", "|---|---|---|---|---|---|---|"]
    L += [f"| {s['id']} | {s['f0']}-{s['f1']} | {s['tc']} | {s['src']} | {s['in']} | {s['line'] or ''} | {'' if s['voice_offset'] is None else s['voice_offset']}{' (VO)' if s['vo'] else ''} |" for s in shots]
    if rep["lines"]: L += ["", "## Lines", ""] + [f"- {k} ({x.get('speaker')}): {x.get('text')}" for k, x in rep["lines"].items()]
    if cues: L += ["", "## SFX cues", ""] + [f"- {c['id']}: " + (f"{c['shot']} f{c['frame']}" if c.get('shot') else f"t={c.get('t')}") + f" [{c.get('layer')}] {c.get('prompt') or ''}" for c in cues]
    open(a.out + ".md", "w").write("\n".join(L) + "\n"); print(f"DELIVERY NOTE ({overall.upper()}, {len(open_items)} open item(s)) -> {a.out}.md")
    sys.exit(0 if overall == "pass" else 2 if overall == "review" else 1)

if __name__ == "__main__": main()
