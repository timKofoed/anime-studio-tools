#!/usr/bin/env python3
"""Apply the safe, mechanical fixes a qa_gate report asks for, write a fixed scene.json and a fix report.

  qa_autofix.py --scene scene.json --qa renders/cut_qa.json --out scene_fixed.json [--assemble renders/cut_fixed.mp4]

Fixes (each one only when the gate's item says exactly where):
  audio click at a cut     -> "cut_fade_ms": 8 (8 ms fades on clip audio and voice WAVs at every join)
  audio click elsewhere    -> "declick" range [t-0.06, t+0.06] (adeclick only there)
  frozen tail of a shot    -> trims the shot to end 2 frames into the frozen run, if its voice still fits
                              (+ 0.10 s); mid-shot freezes and "hold": true shots are left for a person
  true peak over the limit -> sfx under dialogue: remakes the sfx stem ducked (make_sfx.py stem --duck-db 6,
                              needs "sfx": {"cues": ...}); else lowers "sfx" gain_db, or master_gain_db, by the excess
  sync review/fail         -> applies the measured offset (voice offset += offset_s) when |offset_s| <= 0.25 s and
                              the line still fits; "line too short to measure" items are left alone
Anything else (wrong cue, drift, transcript misses, picture pops) is listed under "left_for_review".
With --assemble the fixed scene is rendered with assemble_scene.py --qa once (no loop).
Report: <out>.autofix.json {applied: [...], left_for_review: [...]}. Exit 0 = fixes applied or nothing to fix,
3 = nothing could be fixed but the gate did not pass, 1 = error / re-gated cut still fails.
"""
import argparse, copy, json, os, subprocess, sys, wave

HERE = os.path.dirname(os.path.abspath(__file__))
SIB = os.path.normpath(os.path.join(HERE, "..", "..", "anime-studio-comic-page-to-anime-scene", "scripts"))

def tool(name):
    for d in (HERE, SIB):
        if os.path.isfile(os.path.join(d, name)): return os.path.join(d, name)
    sys.exit(f"cannot find {name} next to qa_autofix.py")

def rp(root, p): return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

def wav_len(p):
    try:
        with wave.open(p) as w: return w.getnframes() / w.getframerate()
    except Exception: return None

def table(cfg):
    t = 0; rows = []
    for s in cfg["shots"]:
        n = int(s["frames"]); rows.append({"id": s["id"], "f0": t, "f1": t + n, "cfg": s}); t += n
    return rows

def shot_at(rows, f): return next((r for r in rows if r["f0"] <= f < r["f1"]), rows[-1] if rows else None)

def voice_fits(s, n, fps, root):
    v = s.get("voice")
    if not v: return True
    L = wav_len(rp(root, v["wav"]))
    return L is None or float(v.get("offset", 0)) + L + 0.10 <= n / fps

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True); ap.add_argument("--qa", required=True, help="qa_gate <out>.json")
    ap.add_argument("--out", required=True, help="fixed scene.json (written next to --scene so relative paths hold)")
    ap.add_argument("--assemble", help="render the fixed scene here with assemble_scene.py --qa")
    ap.add_argument("--duck-db", type=float, default=6.0); ap.add_argument("--tp-target", type=float, default=-1.0)
    ap.add_argument("--max-sync-nudge", type=float, default=0.25)
    a = ap.parse_args()
    cfg = json.load(open(a.scene)); qa = json.load(open(a.qa)); root = os.path.dirname(os.path.abspath(a.scene))
    if os.path.dirname(os.path.abspath(a.out)) != root: sys.exit("--out must be in the same directory as --scene")
    fps = int(cfg.get("fps", 24)); new = copy.deepcopy(cfg); rows = table(new); C = qa.get("checks", {})
    applied, left = [], []
    def note(check, it, why): left.append({"check": check, "start_frame": it.get("start_frame"), "end_frame": it.get("end_frame"), "reason": it.get("reason"), "why_not_fixed": why})
    # clicks
    for it in C.get("audio_pops", {}).get("items", []):
        r = it.get("reason", "")
        if "click at the cut" in r:
            if not new.get("cut_fade_ms"): new["cut_fade_ms"] = 8; applied.append({"fix": "cut_fade_ms=8", "for": r})
        elif "audio click at" in r:
            t = it["start_frame"] / fps; rng = [round(max(0, t - 0.06), 3), round(t + 0.06 + 1 / fps, 3)]
            new.setdefault("declick", []).append(rng); applied.append({"fix": f"declick {rng}", "for": r})
        else: note("audio_pops", it, "level jump across a cut: a mix decision")
    # frozen tails (apply from the last shot backwards so frame numbers stay valid)
    fr = sorted(C.get("frozen", {}).get("items", []), key=lambda i: -i["start_frame"])
    for it in fr:
        s = shot_at(rows, it["start_frame"])
        if s is None or s["cfg"].get("hold"): note("frozen", it, "held on purpose"); continue
        if it["end_frame"] < s["f1"] - 3: note("frozen", it, "freeze in the middle of the shot: regenerate or pick another take"); continue
        n_new = it["start_frame"] - s["f0"] + 2
        if n_new < fps // 2: note("frozen", it, "trim would leave under 0.5 s"); continue
        if not voice_fits(s["cfg"], n_new, fps, root): note("frozen", it, f"voice would not fit in {n_new} frames"); continue
        applied.append({"fix": f"{s['id']} frames {s['cfg']['frames']} -> {n_new}", "for": it["reason"]}); s["cfg"]["frames"] = n_new
    # true peak
    lm = C.get("loudness", {}).get("metrics", {}); P = lm.get("true_peak_dbtp")
    tp_items = [i for i in C.get("loudness", {}).get("items", []) if "true peak" in i.get("reason", "")]
    if tp_items and P is not None:
        ex = round(P - a.tp_target + 0.3, 1); sf = new.get("sfx") or {}
        if sf.get("path") and sf.get("cues") and float(sf.get("duck_db", 0)) <= 0:
            stem = rp(root, sf["path"]); cmd = [sys.executable, tool("make_sfx.py"), "stem", "--cues", rp(root, sf["cues"]), "--out", stem,
                                                 "--scene", os.path.abspath(a.scene), "--duck-db", str(a.duck_db)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0: sf["duck_db"] = a.duck_db; applied.append({"fix": f"sfx stem re-made ducked {a.duck_db} dB under dialogue", "for": tp_items[0]["reason"]})
            else: sf["gain_db"] = round(float(sf.get("gain_db", 0)) - ex, 1); applied.append({"fix": f"sfx gain_db -> {sf['gain_db']} (duck failed: {r.stderr.strip()[-120:]})", "for": tp_items[0]["reason"]})
        elif sf.get("path"):
            sf["gain_db"] = round(float(sf.get("gain_db", 0)) - ex, 1); applied.append({"fix": f"sfx gain_db -> {sf['gain_db']}", "for": tp_items[0]["reason"]})
        else:
            new["master_gain_db"] = round(float(new.get("master_gain_db", -1.5)) - ex, 1); applied.append({"fix": f"master_gain_db -> {new['master_gain_db']}", "for": tp_items[0]["reason"]})
    # sync nudges
    fp = os.path.splitext(a.qa)[0] + "_sync.failures.json"
    if os.path.isfile(fp):
        for f in json.load(open(fp)).get("failures", []):
            s = next((r for r in rows if r["id"] == f.get("id")), None); off = f.get("offset_s")
            it = {"start_frame": f.get("start_frame"), "end_frame": f.get("end_frame"), "reason": f"{f.get('id')}: {f.get('reason')}"}
            if s is None or off is None or not s["cfg"].get("voice"): note("sync", it, "no shot/voice to nudge"); continue
            if "too short" in (f.get("reason") or ""): note("sync", it, "line too short to measure: offset not trusted"); continue
            if abs(off) > a.max_sync_nudge: note("sync", it, f"offset {off:+.3f} s is over {a.max_sync_nudge} s: re-run auto_lipsync"); continue
            c = copy.deepcopy(s["cfg"]); c["voice"]["offset"] = round(float(c["voice"].get("offset", 0)) + off, 3)
            if not voice_fits(c, int(c["frames"]), fps, root) or c["voice"]["offset"] < 0: note("sync", it, "nudged voice would not fit"); continue
            applied.append({"fix": f"{s['id']} voice offset {s['cfg']['voice'].get('offset', 0)} -> {c['voice']['offset']}", "for": it["reason"]}); s["cfg"]["voice"] = c["voice"]
    handled = {"audio_pops", "frozen", "loudness"}
    if os.path.isfile(fp):
        handled.add("sync")
    for k, ch in C.items():
        if k == "loudness":
            for it in ch.get("items", []):
                if "true peak" not in it.get("reason", ""): note(k, it, "loudness target: set master_gain_db by hand")
            continue
        if k in handled:
            continue
        items = ch.get("items") or []
        if items:
            for it in items: note(k, it, "needs a person (see the reason)")
        elif ch.get("status") not in (None, "pass", "ok", "skip"):
            note(k, {"reason": ch.get("summary") or f"{k}: {ch.get('status')}"}, "needs a person (see the reason)")
    json.dump(new, open(a.out, "w"), indent=1); json.dump({"scene": a.scene, "qa": a.qa, "out": a.out, "applied": applied, "left_for_review": left},
                                                          open(a.out + ".autofix.json", "w"), indent=1)
    print(f"{len(applied)} fix(es) applied, {len(left)} item(s) left for review -> {a.out}")
    for x in applied: print("  fixed:", x["fix"])
    for x in left: print(f"  review: [{x['check']}] {x['reason']} ({x['why_not_fixed']})")
    if a.assemble and applied:
        r = subprocess.run([sys.executable, tool("assemble_scene.py"), "--config", a.out, "--output", a.assemble, "--qa"])
        sys.exit(0 if r.returncode in (0, 2) else 1)
    sys.exit(0 if applied or qa.get("pass") else 3)

if __name__ == "__main__": main()
