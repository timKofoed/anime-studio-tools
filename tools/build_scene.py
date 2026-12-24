#!/usr/bin/env python3
"""shotlist.json (+ auto_lipsync.py results) -> scene.json for assemble_scene.py / qa_gate.py, and the ambience bed.

    build_scene.py --shotlist shotlist.json --lipsync ls --out scene.json [--bed work/bed.wav] [--sfx-stem work/sfx_stem.wav]

- dialogue shots: src = <lipsync>/<id>.mp4, voice offset from <lipsync>/<id>_plan.json ("voice_offset"), frames from the
  shotlist or the plan. vo shots: the original clip, "vo": true (sync check skips them), voice at "voice_offset" (0.5 s).
  action shots: the clip, frames from the shotlist or the clip length minus 2 frames. "in" is kept (split shots).
- total_frames: the last shot is shortened or lengthened (within its clip) so the cut has exactly that length.
- Ambience: each shot's "ambience" (or its setting's) names an entry of "ambience" (a WAV, looped, or a make_ambient.py
  kind, rendered once into work/amb_<name>.wav). The bed follows the shots with 0.5 s crossfades at changes -> --bed.
- sfx: when the shotlist has sfx.cues and --sfx-stem exists, scene.json gets "sfx": {"path", "cues"}.
Checks before writing: every voice fits its shot (offset >= 0 and offset + line <= shot length) and every source has
enough frames for in + frames. Problems are listed in <out>.build.json; exit 1 if any.
Deterministic: same inputs, same scene.json and bed.
"""
import argparse, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SR = 48000

def probe_frames(p, fps):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
         "-show_entries", "stream=nb_read_frames,nb_frames:format=duration", "-of", "json", p],
        text=True,
    )
    j = json.loads(out)
    streams = j.get("streams") or []
    if streams:
        for key in ("nb_read_frames", "nb_frames"):
            val = streams[0].get(key)
            if val is not None and str(val).isdigit() and int(val) > 0:
                return int(val)
    d = float((j.get("format") or {}).get("duration") or 0.0)
    return int(round(d * fps))

def dur(p): return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]))

def decode(p):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(r, np.float32).copy()

def write_wav(path, x):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", "pcm_s16le", path],
                   input=np.clip(x, -1, 1).astype(np.float32).tobytes(), check=True)

def ambience_source(SL, d, name, workdir, seconds):
    spec = d["ambience"][name]
    if isinstance(spec, str): return SL.rp(d, spec)
    out = os.path.join(workdir, f"amb_{name}.wav")
    if not os.path.isfile(out):
        subprocess.run([sys.executable, os.path.join(HERE, "make_ambient.py"), "--kind", spec.get("kind", name), "--duration", str(int(seconds) + 2),
                        "--output", out, "--seed", str(spec.get("seed", 7))], check=True, stdout=subprocess.DEVNULL)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--shotlist", required=True); ap.add_argument("--lipsync", default="ls"); ap.add_argument("--out", default="scene.json")
    ap.add_argument("--bed", default="work/bed.wav"); ap.add_argument("--sfx-stem", default="work/sfx_stem.wav")
    ap.add_argument("--no-sfx", action="store_true", help="leave sfx out (e.g. the first assembly that SFX is spotted on)")
    a = ap.parse_args()
    sys.path.insert(0, HERE); import shotlist as SL
    d = SL.load(a.shotlist); fps = int(d.get("fps", 24)); root = os.path.dirname(os.path.abspath(a.out))
    rel = lambda p: os.path.relpath(p, root)
    errs, warns = SL.validate(d)
    shots, problems, used = [], list(errs), 0
    sets = d.get("settings") or {}; n = len(d["shots"])
    for i, s in enumerate(d["shots"]):
        sid, kind = s["id"], s.get("kind", "action"); lid, ln = SL.line_of(d, s); clip = SL.rp(d, s["clip"]); i0 = int(s.get("in", 0))
        e = {"id": sid, "clip_audio": bool(s.get("clip_audio", False))}
        if kind == "dialogue":
            plan_p = os.path.join(a.lipsync, f"{sid}_plan.json")
            if not os.path.isfile(plan_p): problems.append(f"{sid}: no lip-sync result {plan_p} (run auto_lipsync.py)"); continue
            p = json.load(open(plan_p)); src = os.path.abspath(os.path.join(a.lipsync, f"{sid}.mp4"))
            e.update(src=rel(src), frames=int(s.get("frames") or p["frames"]), voice={"wav": rel(SL.rp(d, ln["wav"])), "offset": float(p["voice_offset"])})
            avail = probe_frames(src, fps)
        else:
            avail = probe_frames(clip, fps) - i0
            e.update(src=rel(clip), frames=int(s.get("frames") or (avail - 2)))
            if i0: e["in"] = i0
            if kind == "vo": e.update(vo=True, voice={"wav": rel(SL.rp(d, ln["wav"])), "offset": float(s.get("voice_offset", 0.5))})
        if ln:
            e.update(speaker=d["characters"][ln["speaker"]].get("name", ln["speaker"]), line=SL.spoken(ln["text"]))
        for k in ("hold", "flash", "fit", "viseme", "composite", "locomotion", "gaze"):
            if k in s: e[k] = s[k]
        if i == n - 1 and d.get("total_frames"): e["frames"] = int(d["total_frames"]) - used
        if e["frames"] > avail: problems.append(f"{sid}: needs {e['frames']} frames, source has {avail}")
        if e.get("voice"):
            L = dur(SL.rp(d, ln["wav"])); o = e["voice"]["offset"]
            if o < 0 or o + L > e["frames"] / fps + 0.02: problems.append(f"{sid}: voice {o:.2f}+{L:.2f} s does not fit {e['frames'] / fps:.2f} s")
        e["_amb"] = s.get("ambience") or sets.get(s.get("setting"), {}).get("ambience")
        used += e["frames"]; shots.append(e)
    T = used / fps; mix = d.get("mix") or {}
    cfg = {"title": d.get("title", ""), "fps": fps, "size": d.get("size", [1280, 720]), "crf": int(mix.get("crf", 18)),
           "fade_in": float(d.get("fade_in", 0)), "fade_out": float(d.get("fade_out", 0)),
           "voice_gain_db": mix.get("voice_gain_db", 4), "limit": mix.get("limit", 0.84), "master_gain_db": mix.get("master_gain_db", -1.5)}
    for k in ("cut_fade_ms", "declick"):
        if mix.get(k): cfg[k] = mix[k]
    for k in ("qa", "language"):
        if d.get(k): cfg[k] = d[k]
    names = [s["_amb"] for s in shots]
    if any(names) and not problems:
        bed = np.zeros(int(T * SR) + SR, np.float32); t = 0; xf = int(0.5 * SR); cache = {}
        segs = []
        for s, nm in zip(shots, names):
            a0, a1 = int(t / fps * SR), int((t + s["frames"]) / fps * SR); t += s["frames"]
            if segs and segs[-1][0] == nm: segs[-1][2] = a1
            else: segs.append([nm, a0, a1])
        for nm, a0, a1 in segs:
            if not nm: continue
            if nm not in cache: cache[nm] = decode(ambience_source(SL, d, nm, os.path.join(root, "work"), T))
            src = cache[nm]; b0, b1 = max(0, a0 - xf // 2), min(len(bed), a1 + xf // 2)
            seg = np.resize(np.roll(src, -(b0 % len(src))), b1 - b0).astype(np.float32)
            env = np.ones(b1 - b0, np.float32); k = min(xf, (b1 - b0) // 2)
            if b0 > 0: env[:k] = np.linspace(0, 1, k)
            if b1 < len(bed): env[-k:] = np.linspace(1, 0, k)
            bed[b0:b1] += seg * env
        pk = np.abs(bed).max()
        if pk > 0: bed = bed / pk * 0.5
        write_wav(a.bed, bed[: int(T * SR) + 1]); cfg["ambient"] = {"path": rel(os.path.abspath(a.bed)), "volume": mix.get("ambient_volume", 0.6), "duck": True}
    sx = d.get("sfx") or {}
    if sx.get("cues") and not a.no_sfx:
        if os.path.isfile(a.sfx_stem): cfg["sfx"] = {"path": rel(os.path.abspath(a.sfx_stem)), "cues": rel(SL.rp(d, sx["cues"])), "duck_db": float(sx.get("duck_db", 0))}
        else: warns.append(f"sfx stem {a.sfx_stem} not made yet (make_sfx.py stem); scene written without sfx")
    for s in shots: s.pop("_amb", None)
    if d.get("qa"): cfg["qa"] = d["qa"]
    cfg["shots"] = shots
    rep = {"out": a.out, "ok": not problems, "problems": problems, "warnings": warns, "shots": len(shots), "frames": used, "seconds": round(T, 3)}
    json.dump(rep, open(os.path.splitext(a.out)[0] + ".build.json", "w"), indent=1)
    if problems:
        print("\n".join("PROBLEM " + p for p in problems)); print(f"BUILD_SCENE FAIL: {len(problems)} problem(s)"); return 1
    json.dump(cfg, open(a.out, "w"), indent=1)
    for w in warns: print("note:", w)
    print(f"BUILD_SCENE OK: {len(shots)} shots, {used} frames, {T:.3f} s -> {a.out}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
