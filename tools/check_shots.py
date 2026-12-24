#!/usr/bin/env python3
"""Check every generated clip right after it comes back: length, speech, a face, and costume/character drift.

    check_shots.py --shotlist shotlist.json --out work/qa/shots           # every shot with a clip (or --only S47)
    check_shots.py --clips shots/S47.mp4 shots/S48.mp4 --kind action --out work/qa/s47

Per clip (all frame numbers are 0-based frames of that clip):
  length   clip shorter than the shot needs (in + frames, the last shot's share of total_frames, else 90% of duration; + 2 frames)                     -> fail
  speech   dialogue shot whose own audio has under 0.3 s of speech (the mouth will not move)      -> fail
  face     dialogue shot with an anime face in under 30% of sampled frames (sync cannot be measured) -> review
  costume  the visible skin share of the torso (below the largest face) rises by >= 0.08 against the
           first third of the clip in at least 2 samples in a row (0.5 s): an outfit that opens up or comes off -> review
  palette  the torso colour histogram moves away from the clip's first third (Bhattacharyya >= 0.45) and is
           an outlier among all checked clips (robust z >= 3.5): the outfit changed colour/material -> review
  ref      (shots with characters that have a "sheet") torso colours far from the sheet's (distance >= 0.6 and
           a robust outlier among that character's shots): off-model character                    -> review
Faces come from the anime face cascade (models/lbpcascade_animeface.xml, installed by setup_envs.sh); the torso is a
box under the face (2.6 face widths wide, 1.15-4 face heights down). Frames are sampled 4 per second.
Writes <out>.json (per clip: status, items with start_frame/end_frame/reason, metrics) and <out>.md; last line
CHECK_SHOTS PASS|REVIEW|FAIL. Exit 0 pass, 1 fail, 2 review only. Deterministic.
Look only at the listed ranges; a review clip is regenerated or kept with a note.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
TH = {"min_speech_s": 0.3, "face_frac": 0.3, "skin_rise": 0.08, "palette": 0.45, "palette_z": 3.5, "palette_abs": 0.65, "ref": 0.6, "ref_z": 3.5, "ref_abs": 0.75, "min_samples": 2}

def cascade():
    env_root = os.environ.get("ANIME_STUDIO", "")
    candidates = [
        os.environ.get("ANIME_FACE_CASCADE", ""),
        os.path.join(env_root, "models", "lbpcascade_animeface.xml") if env_root else "",
        os.path.join(HERE, "..", "models", "lbpcascade_animeface.xml"),
        "/workspace/anime-studio/models/lbpcascade_animeface.xml",
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty(): return c
    sys.exit("anime face cascade not found (models/lbpcascade_animeface.xml; run setup_envs.sh or set ANIME_FACE_CASCADE)")

def skin(img):
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(int); H, S, V = h[..., 0], h[..., 1], h[..., 2]
    return ((H <= 22) | (H >= 172)) & (S >= 25) & (S <= 160) & (V >= 110)

def torso(img, casc):
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    fs = casc.detectMultiScale(g, 1.1, 4, minSize=(18, 18))
    if len(fs) == 0: return None, None
    x, y, w, h = max(fs, key=lambda r: (r[2] * r[3], -r[0])); cx = x + w / 2
    x0, x1 = int(max(0, cx - 1.3 * w)), int(min(img.shape[1], cx + 1.3 * w)); y0, y1 = int(y + 1.15 * h), int(min(img.shape[0], y + 4.0 * h))
    if y1 - y0 < h: return (x, y, w, h), None
    return (x, y, w, h), img[y0:y1, x0:x1]

def hist(c):
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV); x = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256]); return cv2.normalize(x, x).flatten()

def probe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets,r_frame_rate",
                        "-of", "json", p], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]; a, b = s["r_frame_rate"].split("/"); return int(s["nb_read_packets"]), float(a) / float(b)

def speech_s(p):
    sys.path.insert(0, HERE)
    try:
        from audiolib import load, energy_phrases
        x = load(p)
    except Exception:
        return 0.0
    if not len(x): return 0.0
    return float(sum(e - s for s, e in energy_phrases(x)))

def analyse(path, casc, step):
    n, fps = probe(path); cap = cv2.VideoCapture(path); rows = []
    try:
        for f in range(0, n, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
            if not ok: continue
            im = cv2.resize(im, (640, int(round(640 * im.shape[0] / im.shape[1]))))
            face, t = torso(im, casc)
            rows.append({"frame": f, "face": face is not None, "skin": None if t is None else float(skin(t).mean()), "hist": None if t is None else hist(t)})
    finally:
        cap.release()
    return n, fps, rows

def runs_of(frames, step, min_samples=1):
    out = []
    for f in frames:
        if out and f - out[-1][1] <= step: out[-1][1] = f; out[-1][2] += 1
        else: out.append([f, f, 1])
    return [(a, b) for a, b, k in out if k >= min_samples]

def apply_drift_checks(res, th=TH, per_second=4):
    """Flag palette and reference drift: robust z-score when >= 5 samples, absolute fallback when < 5."""
    def robust_z(vals):
        v = np.array(vals); med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 or 1e-6; return (v - med) / mad
    pal = [(r, r["metrics"]["palette_max"]) for r in res if "palette_max" in r.get("metrics", {})]
    if len(pal) >= 5:
        for (r, v), z in zip(pal, robust_z([v for _, v in pal])):
            r["metrics"]["palette_z"] = round(float(z), 2)
            if v >= th["palette"] and z >= th["palette_z"]:
                fr = [f for f, x in r["metrics"]["_dist"] if x >= th["palette"]]; step = max(1, int(round(r["metrics"]["fps"] / per_second)))
                for f0, f1 in runs_of(fr, step, th["min_samples"]):
                    r["items"].append({"start_frame": f0, "end_frame": min(r["metrics"]["frames"] - 1, f1 + step - 1), "check": "palette", "severity": "review",
                                       "reason": f"torso colours move away from the clip's start (distance {v:.2f}, z {z:.1f} among {len(pal)} clips)"})
    else:
        for r, v in pal:
            if v >= th["palette_abs"]:
                fr = [f for f, x in r["metrics"]["_dist"] if x >= th["palette_abs"]]; step = max(1, int(round(r["metrics"]["fps"] / per_second)))
                for f0, f1 in runs_of(fr, step, th["min_samples"]):
                    r["items"].append({"start_frame": f0, "end_frame": min(r["metrics"]["frames"] - 1, f1 + step - 1), "check": "palette", "severity": "review",
                                       "reason": f"torso colours move away from the clip's start (distance {v:.2f} >= {th['palette_abs']:.2f}, absolute fallback with {len(pal)} clip(s))"})
    byc = {}
    for r in res:
        for c, v in (r.get("metrics", {}).get("ref") or {}).items(): byc.setdefault(c, []).append((r, v))
    for c, lst in byc.items():
        if len(lst) >= 5:
            for (r, v), z in zip(lst, robust_z([v for _, v in lst])):
                if v >= th["ref"] and z >= th["ref_z"]:
                    r["items"].append({"start_frame": 0, "end_frame": r["metrics"]["frames"] - 1, "check": "ref", "severity": "review",
                                       "reason": f"character {c}: torso colours far from the model sheet (distance {v:.2f}, z {z:.1f} among {len(lst)} shots)"})
        else:
            for r, v in lst:
                if v >= th["ref_abs"]:
                    r["items"].append({"start_frame": 0, "end_frame": r["metrics"]["frames"] - 1, "check": "ref", "severity": "review",
                                       "reason": f"character {c}: torso colours far from the model sheet (distance {v:.2f} >= {th['ref_abs']:.2f}, absolute fallback with {len(lst)} shot(s))"})

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--shotlist"); ap.add_argument("--only", default=""); ap.add_argument("--clips", nargs="*")
    ap.add_argument("--kind", default="action", help="kind for --clips (dialogue checks speech and face)")
    ap.add_argument("--out", required=True); ap.add_argument("--per-second", type=int, default=4)
    ap.add_argument("--set", action="append", default=[], help="threshold override, e.g. --set skin_rise=0.1")
    a = ap.parse_args()
    for kv in a.set: k, v = kv.split("=", 1); TH[k] = float(v)
    jobs = []
    if a.shotlist:
        sys.path.insert(0, HERE); import shotlist as SL
        d = SL.load(a.shotlist); only = set(x for x in a.only.split(",") if x); fps0 = int(d.get("fps", 24)); seen = set()
        chars = d.get("characters") or {}
        used = 0; last = d["shots"][-1]["id"] if d.get("shots") else None
        for s in d["shots"]:
            fr = s.get("frames")
            if s["id"] == last and d.get("total_frames") and used is not None: fr = int(d["total_frames"]) - used   # last shot fills the cut
            used = used + int(fr) if (used is not None and fr) else None
            if not s.get("clip") or (only and s["id"] not in only): continue
            clip = SL.rp(d, s["clip"])
            need = int(s.get("in", 0)) + int(fr) if fr else int(float(s.get("duration", 0)) * fps0 * 0.9)
            refs = {c: SL.rp(d, chars[c]["sheet"]) for c in s.get("characters", []) if chars.get(c, {}).get("sheet")}
            key = (clip, s.get("kind"))
            if key in seen: continue
            seen.add(key); jobs.append({"id": s["id"], "clip": clip, "kind": s.get("kind", "action"), "need": need, "refs": refs, "locomotion": s.get("locomotion"), "gaze": s.get("gaze")})
    for c in a.clips or []:
        for p in sorted(glob.glob(c)): jobs.append({"id": os.path.splitext(os.path.basename(p))[0], "clip": p, "kind": a.kind, "need": 0, "refs": {}})
    if not jobs: ap.error("nothing to check")
    casc = cascade(); res = []; ref_h = {}
    for j in jobs:
        items = []; m = {}
        if not os.path.isfile(j["clip"]):
            res.append({**j, "status": "fail", "items": [{"start_frame": 0, "end_frame": 0, "check": "length", "reason": "clip missing"}], "metrics": {}}); continue
        n, fps, rows = analyse(j["clip"], casc, max(1, int(round(24 / a.per_second))))
        step = max(1, int(round(fps / a.per_second))); m.update(frames=n, fps=round(fps, 3))
        if j["need"] and n < j["need"] + 2: items.append({"start_frame": n - 1, "end_frame": n - 1, "check": "length", "severity": "fail", "reason": f"clip has {n} frames, the shot needs {j['need']} + 2"})
        if j["kind"] == "dialogue":
            sp = speech_s(j["clip"]); m["speech_s"] = round(sp, 2)
            if sp < TH["min_speech_s"]: items.append({"start_frame": 0, "end_frame": n - 1, "check": "speech", "severity": "fail", "reason": f"only {sp:.2f} s of speech in the clip's own audio: the mouth will not move to a line"})
            ff = np.mean([r["face"] for r in rows]) if rows else 0; m["face_frac"] = round(float(ff), 2)
            if ff < TH["face_frac"]: items.append({"start_frame": 0, "end_frame": n - 1, "check": "face", "severity": "review", "reason": f"face found in {ff:.0%} of sampled frames (speaker small, turned or hidden): lip sync cannot be measured"})
        tv = [r for r in rows if r["skin"] is not None]; m["torso_samples"] = len(tv)
        if len(tv) >= 3:
            k = max(1, len(tv) // 3); base_s = float(np.median([r["skin"] for r in tv[:k]])); base_h = np.mean([r["hist"] for r in tv[:k]], 0).astype(np.float32)
            rise = [(r["frame"], r["skin"] - base_s) for r in tv]; m["skin_first_third"] = round(base_s, 3); m["skin_max_rise"] = round(max(x for _, x in rise), 3)
            bad = [f for f, x in rise if x >= TH["skin_rise"]]
            for f0, f1 in runs_of(bad, step, TH["min_samples"]):
                mx = max(x for f, x in rise if f0 <= f <= f1)
                items.append({"start_frame": f0, "end_frame": min(n - 1, f1 + step - 1), "check": "costume", "severity": "review",
                              "reason": f"torso skin share rises by {mx:.2f} (from {base_s:.2f}): outfit opening up or changing during the shot"})
            dist = [(r["frame"], float(cv2.compareHist(base_h, r["hist"], cv2.HISTCMP_BHATTACHARYYA))) for r in tv]
            m["palette_max"] = round(max(x for _, x in dist), 3); m["_dist"] = dist
            for c, sheet in j["refs"].items():
                if sheet not in ref_h:
                    im = cv2.imread(sheet); ref_h[sheet] = None
                    if im is not None:
                        im = cv2.resize(im, (640, int(round(640 * im.shape[0] / im.shape[1])))); _, t = torso(im, casc)
                        ref_h[sheet] = hist(t) if t is not None else None
                if ref_h[sheet] is not None:
                    m.setdefault("ref", {})[c] = round(float(np.median([cv2.compareHist(ref_h[sheet], r["hist"], cv2.HISTCMP_BHATTACHARYYA) for r in tv])), 3)
        if j.get("locomotion"):
            loc = j["locomotion"]
            lmode = loc if isinstance(loc, str) else loc.get("mode", "run")
            lout = f"{a.out}_{j['id']}_locomotion"
            lcmd = [sys.executable, os.path.join(HERE, "check_locomotion.py"), "--video", j["clip"], "--mode", lmode, "--out", lout]
            if isinstance(loc, dict) and loc.get("bbox"):
                bb = loc["bbox"]
                lcmd += ["--bbox", ",".join(map(str, bb)) if isinstance(bb, (list, tuple)) else str(bb)]
            if isinstance(loc, dict) and loc.get("ground_y") is not None:
                lcmd += ["--ground-y", str(loc["ground_y"])]
            subprocess.run(lcmd, capture_output=True, text=True)
            if os.path.isfile(lout + ".json"):
                lrep = json.load(open(lout + ".json"))
                m["locomotion"] = {"mode": lmode, "overall": lrep.get("overall"), "sheet": lrep.get("sheet")}
                for it in lrep.get("items", []):
                    items.append({"start_frame": it["start_frame"], "end_frame": it["end_frame"], "check": "locomotion:" + it["check"], "severity": it.get("severity", "review"), "reason": it["reason"]})
        if j.get("gaze"):
            gz = j["gaze"]
            gmode = gz if isinstance(gz, str) else gz.get("mode", "mutual")
            gout = f"{a.out}_{j['id']}_gaze"
            gcmd = [sys.executable, os.path.join(HERE, "check_gaze.py"), "--video", j["clip"], "--mode", gmode, "--out", gout]
            if isinstance(gz, dict) and gz.get("target"):
                tg = gz["target"]
                gcmd += ["--target", ",".join(map(str, tg)) if isinstance(tg, (list, tuple)) else str(tg)]
            if isinstance(gz, dict) and gz.get("eyes"):
                gcmd += ["--eyes", gz["eyes"]]
            subprocess.run(gcmd, capture_output=True, text=True)
            if os.path.isfile(gout + ".json"):
                grep = json.load(open(gout + ".json"))
                m["gaze"] = {"mode": gmode, "overall": grep.get("overall"), "sheet": grep.get("sheet")}
                for it in grep.get("items", []):
                    items.append({"start_frame": it["start_frame"], "end_frame": it["end_frame"], "check": "gaze:" + it["check"], "severity": it.get("severity", "review"), "reason": it["reason"]})
        res.append({**j, "items": items, "metrics": m})
    # cross-clip outliers: palette drift and reference distance (with absolute fallback when < 5 samples)
    apply_drift_checks(res, TH, a.per_second)
    for r in res:
        r.get("metrics", {}).pop("_dist", None)
        sev = [i.get("severity", "fail") for i in r["items"]]; r.setdefault("status", "fail" if "fail" in sev else ("review" if "review" in sev else "pass"))
    flagged = [{"id": r["id"], "clip": r["clip"], **i} for r in res for i in r["items"]]
    sts = [r["status"] for r in res]; overall = "fail" if "fail" in sts else ("review" if "review" in sts else "pass")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump({"overall": overall, "thresholds": TH, "clips": res, "look_at": flagged}, open(a.out + ".json", "w"), indent=1, default=float)
    md = [f"# check_shots: {overall.upper()} ({len(res)} clips)", ""] + [f"- {f['id']} frames {f['start_frame']}-{f['end_frame']} `{f['check']}`: {f['reason']}" for f in flagged]
    open(a.out + ".md", "w").write("\n".join(md or ["- nothing"]) + "\n")
    print(f"CHECK_SHOTS {overall.upper()}: {len(flagged)} range(s) in {len({f['id'] for f in flagged})} clip(s) -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]

if __name__ == "__main__":
    sys.exit(main())
