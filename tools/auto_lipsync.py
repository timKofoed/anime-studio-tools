#!/usr/bin/env python3
"""Lip-sync every dialogue shot with no hand tuning: span candidates -> warp -> sync check -> offset nudge -> best.

    auto_lipsync.py --shotlist shotlist.json --outdir ls                 # every "dialogue" shot (or --only S06,S08)
    auto_lipsync.py --clip shots/S06.mp4 --line lines/L03.wav --id S06 --outdir ls [--frames 120]

Per shot (scripted version of docs/recipes/sync-check.md steps 1-3):
 1. phrase_spans.py on the clip (the generator's own speech) and on the line (cached in <outdir>/spans.json).
 2. Candidates: snapped spans per phrase (made monotonic), one snapped span, loudness spans, and "rate 1.0" spans
    (the line's length from the clip's first spoken frame, and 0.1 s earlier).
 3. warp_lipsync.py --method nearest for each, then sync_check.py clip against the original clip.
 4. Not approved and the measured offset fits the shot: move the voice by the measured offset and check again.
 5. Rank: verdict, then |offset| + 0.5 x max rate deviation; rates more than 1.0 away from 1.0 are dropped.
    Lines too short to measure (sync_check "review: line too short") keep the phrase-anchored candidate
    (its offset is not noise), so a short gasp lands where the clip's own gasp was.
 6. --avoid-cues sfx/cues.json (optional): among equally good candidates, prefer the one whose loudest voice moment
    is not within 2 frames of a "hard" SFX peak (a word on a hit adds true peak; make_sfx.py --duck-scene also ducks).
Writes <outdir>/<id>.mp4 + <id>_plan.json (the chosen warp, with "voice_offset"), <id>_auto.json (all candidates)
and <outdir>/auto_lipsync.json (summary: id, verdict, offset_s, voice_offset, frames, rate deviation).
The voice must fit: offset + line length <= frames / fps (frames from --frames / the shotlist, else the plan).
Exit 0 all approved, 2 some review (look only at those shots' ranges), 1 a fail or an error.
"""
import argparse, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
RANK = {"approved": 0, "review": 1, "fail": 2, "error": 3}

def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]))

def fix(sp):
    out = []
    for s, e in sp:
        if out and s < out[-1][1] + 0.02: s = out[-1][1] + 0.02
        if e > s + 0.05: out.append([round(s, 2), round(e, 2)])
    return out

def merge_to(p, n):
    p = [list(x) for x in p]
    while len(p) > n:
        g = [p[i + 1][0] - p[i][1] for i in range(len(p) - 1)]; k = g.index(min(g)); p[k][1] = p[k + 1][1]; del p[k + 1]
    return p

def candidates(c, l):
    out = {}; cs, ls_ = fix(c.get("snapped") or []), fix(l.get("snapped") or [])
    if cs and ls_:
        n = min(len(cs), len(ls_)); out["snapped"] = (merge_to(cs, n), merge_to(ls_, n))
        out["snapped_1"] = ([[cs[0][0], cs[-1][1]]], [[ls_[0][0], ls_[-1][1]]])
        L = ls_[-1][1] - ls_[0][0]
        out["rate1"] = ([[cs[0][0], round(cs[0][0] + L, 2)]], [[ls_[0][0], ls_[-1][1]]])
        e0 = round(max(0.0, cs[0][0] - 0.1), 2); out["rate1_early"] = ([[e0, round(e0 + L, 2)]], [[ls_[0][0], ls_[-1][1]]])
    ce = fix([e for e in c.get("energy", []) if e[1] - e[0] >= 0.25]); le = fix(l.get("energy", []))
    if ce and le and cs:
        ce = [e for e in ce if e[0] < cs[-1][1] + 0.3] or ce[:1]
        n = min(len(ce), len(le)); out["energy"] = (merge_to(ce, n), merge_to(le, n))
    if not out and ce and le:   # Whisper heard nothing in the clip: loudness only
        out["energy_1"] = ([[ce[0][0], ce[-1][1]]], [[le[0][0], le[-1][1]]])
    return out

def fmt(v): return ",".join("%.2f-%.2f" % tuple(x) for x in v)

def sync(clip, out, wav, off):
    r = subprocess.run([PY, os.path.join(HERE, "sync_check.py"), "clip", out, "--audio", wav, "--offset", "%.3f" % off, "--ref", clip],
                       capture_output=True, text=True)
    try: return json.loads(r.stdout)
    except Exception: return {"verdict": "error", "why": (r.stderr or "")[-300:]}

def loud_peak(wav):
    sys.path.insert(0, HERE); from audiolib import load, frame_db
    db, hop = frame_db(load(wav)); return float(db.argmax() * hop)

def spans_for(paths, cache):
    have = json.load(open(cache)) if os.path.isfile(cache) else {}
    need = [p for p in paths if p not in have]
    if need:
        tmp = cache + ".new.json"
        subprocess.run([PY, os.path.join(HERE, "phrase_spans.py"), *need, "--json", tmp], check=True, stdout=subprocess.DEVNULL)
        have.update(json.load(open(tmp))); os.remove(tmp); json.dump(have, open(cache, "w"), indent=1, sort_keys=True)
    return have

def one(sid, clip, line, S, outdir, frames, fps, tail, hard_cues):
    L = dur(line); res = []
    for name, (cs, ls_) in candidates(S[clip], S[line]).items():
        out = f"{outdir}/{sid}__{name}.mp4"; plan = f"{outdir}/{sid}__{name}_plan.json"
        r = subprocess.run([PY, os.path.join(HERE, "warp_lipsync.py"), "--clip", clip, "--clip-spans", fmt(cs), "--line-spans", fmt(ls_),
                            "--out", out, "--plan", plan, "--method", "nearest", "--tail", str(tail)], capture_output=True, text=True)
        if r.returncode or not os.path.isfile(plan):
            res.append({"cand": name, "verdict": "error", "why": (r.stdout + r.stderr)[-200:]}); continue
        p = json.load(open(plan)); nfr = int(frames or p["frames"]); off = float(p["audio_offset"])
        fits = lambda o: o >= 0 and o + L <= nfr / fps + 0.02
        v = sync(clip, out, line, off); tries = [{"voice_offset": round(off, 3), **{k: v.get(k) for k in ("verdict", "offset_s", "r_peak", "why")}}]
        if v.get("verdict") != "approved" and v.get("offset_s") is not None and fits(off + v["offset_s"]):
            o2 = off + v["offset_s"]; v2 = sync(clip, out, line, o2)
            tries.append({"voice_offset": round(o2, 3), **{k: v2.get(k) for k in ("verdict", "offset_s", "r_peak", "why")}})
            if RANK.get(v2.get("verdict"), 3) < RANK.get(v.get("verdict"), 3) or (v2.get("verdict") == v.get("verdict") == "review" and "short" not in str(v.get("why"))):
                v, off = v2, o2
        dev = max(abs(x - 1) for x in p["rates"]); hit = None
        if hard_cues:
            pk = off + loud_peak(line); hit = min((abs(pk - t) for t in hard_cues), default=9)
        res.append({"cand": name, "verdict": v.get("verdict"), "why": v.get("why"), "offset_s": v.get("offset_s"), "voice_offset": round(off, 3),
                    "rate_dev": round(dev, 2), "plan_frames": p["frames"], "fits": fits(off), "src": out, "plan": plan,
                    "clip_spans": fmt(cs), "line_spans": fmt(ls_), "peak_to_hard_cue_s": None if hit is None else round(hit, 3), "tries": tries})
    ok = [r for r in res if r["verdict"] != "error" and r["fits"]]
    ok = [r for r in ok if r["rate_dev"] <= 1.0] or ok
    key = lambda r: (RANK.get(r["verdict"], 3), abs(r["offset_s"] if r["offset_s"] is not None else 9) + 0.5 * r["rate_dev"]
                     + (0.2 if (r["peak_to_hard_cue_s"] is not None and r["peak_to_hard_cue_s"] < 2.0 / fps) else 0))
    best = min(ok, key=key) if ok else None
    if best and best["verdict"] != "approved" and "short" in str(best.get("why")):
        pref = [r for n in ("snapped", "snapped_1", "rate1", "energy") for r in ok if r["cand"] == n and r["verdict"] == best["verdict"] and r["rate_dev"] <= 0.45]
        best = pref[0] if pref else best
    rep = {"id": sid, "clip": clip, "line": line, "line_s": round(L, 3), "frames": frames, "best": best, "candidates": res}
    if best:
        shutil.copyfile(best["src"], f"{outdir}/{sid}.mp4")
        p = json.load(open(best["plan"])); p.update(out=f"{outdir}/{sid}.mp4", voice_offset=best["voice_offset"], candidate=best["cand"])
        json.dump(p, open(f"{outdir}/{sid}_plan.json", "w"), indent=1)
    json.dump(rep, open(f"{outdir}/{sid}_auto.json", "w"), indent=1)
    return rep

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--shotlist"); ap.add_argument("--only", default="")
    ap.add_argument("--clip"); ap.add_argument("--line"); ap.add_argument("--id"); ap.add_argument("--frames", type=int)
    ap.add_argument("--outdir", default="ls"); ap.add_argument("--fps", type=int, default=24); ap.add_argument("--tail", type=float, default=1.0)
    ap.add_argument("--avoid-cues", help="cue sheet (make_sfx.py format, times on this scene's timeline); needs --scene-start for each shot via the shotlist")
    ap.add_argument("--keep-candidates", action="store_true", help="keep every candidate video (default: delete after choosing)")
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); jobs = []
    fps = a.fps
    if a.shotlist:
        sys.path.insert(0, HERE); import shotlist as SL
        d = SL.load(a.shotlist); fps = int(d.get("fps", fps)); only = set(x for x in a.only.split(",") if x)
        for s in d["shots"]:
            if s.get("kind") != "dialogue" or (only and s["id"] not in only): continue
            ln = d["lines"][s["line"]]
            jobs.append((s["id"], os.path.relpath(SL.rp(d, s["clip"])), os.path.relpath(SL.rp(d, ln["wav"])), s.get("frames")))
    elif a.clip and a.line:
        jobs.append((a.id or os.path.splitext(os.path.basename(a.clip))[0], a.clip, a.line, a.frames))
    else:
        ap.error("give --shotlist or --clip and --line")
    hard = []
    if a.avoid_cues and os.path.isfile(a.avoid_cues):
        cs = json.load(open(a.avoid_cues)); t0 = float(cs.get("start", 0))
        hard = [(c.get("shot"), float(c["t"]) - t0 if "t" in c else None, c.get("frame")) for c in cs.get("cues", []) if c.get("layer", "hard") == "hard"]
    S = spans_for(sorted({p for j in jobs for p in j[1:3]}), os.path.join(a.outdir, "spans.json"))
    summary = []
    for sid, clip, line, frames in jobs:
        hc = [f / fps for (sh, t, f) in hard if sh == sid and f is not None]   # shot-anchored hard cues, seconds into the shot
        r = one(sid, clip, line, S, a.outdir, frames, fps, a.tail, hc); b = r["best"] or {}
        summary.append({"id": sid, "verdict": b.get("verdict", "error"), "why": b.get("why"), "candidate": b.get("cand"), "offset_s": b.get("offset_s"),
                        "voice_offset": b.get("voice_offset"), "frames": frames or b.get("plan_frames"), "rate_dev": b.get("rate_dev"),
                        "src": f"{a.outdir}/{sid}.mp4" if b else None})
        print(json.dumps(summary[-1]), flush=True)
        if not a.keep_candidates:
            for c in r["candidates"]:
                for k in ("src", "plan"):
                    if c.get(k) and os.path.isfile(c[k]): os.remove(c[k])
    worst = max((RANK.get(s["verdict"], 3) for s in summary), default=0)
    overall = ["pass", "review", "fail", "fail"][worst]
    json.dump({"overall": overall, "shots": summary}, open(os.path.join(a.outdir, "auto_lipsync.json"), "w"), indent=1)
    print(f"AUTO_LIPSYNC {overall.upper()}: " + ", ".join(f"{s['id']}={s['verdict']}" for s in summary))
    return {"pass": 0, "review": 2, "fail": 1}[overall]

if __name__ == "__main__":
    sys.exit(main())
