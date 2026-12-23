#!/usr/bin/env python3
"""One QA gate for an anime scene or episode render: runs the existing checkers plus cheap whole-video checks and
lists only the frames that need a look.

    qa_gate.py --config scene.json --video renders/final.mp4 --out work/qa/final        # a section or the final cut
    qa_gate.py --config scene.json --out work/qa/shots                                  # no video yet: per-shot checks only
    qa_gate.py ... --skip transcript,sync        # comma list of check names to leave out (see CHECKS)
    qa_gate.py ... --reuse                       # reuse checker results newer than the video (fast re-run)

Checks (name: what, default thresholds; all overridable in scene.json "qa", see docs/recipes/qa-gate.md):
  length        frame count, fps, size vs scene.json; audio vs video length (review > 0.05 s, fail > 0.10 s)
  black         black frames (mean luma <= 20) outside fades / "black_ok" ranges; last frame must be black when fade_out > 0
  frozen        runs of identical frames >= 18 (0.75 s) review, >= 48 (2 s) fail; shots with "hold": true are skipped
  duplicates    a cut whose first frame equals the previous frame (fail); isolated duplicate frames in smooth-motion shots
  picture_pops  unplanned jumps (not at a shot boundary) and one-frame flashes/stale frames
  audio_pops    clicks at cut boundaries (fail) and anywhere (review); level jump over a cut
  loudness      integrated LUFS (review outside -18..-12, fail outside -24..-9), true peak (review > -1.0, fail > -0.3 dBTP), clipped samples
  silent_gaps   mix silent for >= 0.4 s (review; fail inside a dialogue window); dialogue present in the mix where a voice WAV is placed
  sfx           every cue of sfx.cues (cue sheet): present at its time (+-0.10 s), not clipped, peak not under -30 dBFS, and in the final mix
                (cues anchored to "shot" + "frame" are placed through the scene's shot table)
  sfx_picture   every "hard" cue (contact sound) has a motion event in the picture (onset, peak, impact, cut, flash; see
                spot_sfx.py) within +-3 frames (review otherwise; "picture": false on a cue = off-screen sound, skipped)
  transcript    transcribe_check on the dialogue stem (voices rebuilt from scene.json), never on the mix: HIT >= 0.7, review >= 0.5, else fail;
                a missed line is asked again on its own stretch, and a short line (<= 2 words or < 1.2 s) once more on its stretch of
                the stem with 0.6 s either side and 0.5 s of silence in front (Whisper drops short lines at the start of a window)
  sync          sync_check.py scene (its failures.json): fail / review per shot
  viseme        viseme_lipsync.py check for shots with "viseme": {...}
  composite     check_path_motion.py + check_composite.py for shots with "composite": {...}
  locomotion    check_locomotion.py for shots with "locomotion": "run"|"walk"|"fly"|"zero_g"|{...}
  gaze          check_gaze.py for shots with "gaze": "mutual"|"camera"|{"mode":"target","target":[x,y]}

Output: <out>.json (overall pass|review|fail, per-check status/summary/items/thresholds, waived items, flat "look_at" list of
{start_frame, end_frame, time_s, check, reason, shot}), <out>.md (short summary). Last stdout line:
QA_GATE PASS|REVIEW|FAIL: n ranges -> <out>.json. Exit code 0 pass, 1 fail, 2 review only.
Read only the look_at frames; everything else was measured.

Frame numbers are 0-based frames of --video (the assembled cut). Checkers that work on shot clips are mapped to cut frames
as shot_start + (clip_frame - shot "in").
"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 48000
CHECKS = ["length", "black", "frozen", "duplicates", "picture_pops", "audio_pops", "loudness", "silent_gaps",
          "sfx", "sfx_picture", "transcript", "sync", "viseme", "composite", "locomotion", "gaze"]
DEFAULTS = {
    "av_review_s": 0.05, "av_fail_s": 0.10,
    "black_luma": 20.0, "black_p99": 40.0,
    "frozen_eps": 0.02, "frozen_review": 18, "frozen_fail": 48,
    "dup_eps": 0.02, "dup_smooth_max_frac": 0.05,
    "pop_diff": 8.0, "jump_abs": 14.0, "jump_ratio": 6.0, "pop_ratio": 0.4,
    "click_abs": 0.05, "click_abs_global": 0.25, "click_ratio": 10.0, "cut_click_ratio": 8.0, "cut_level_jump_db": 12.0,
    "dup_min_count": 3, "step_min_jumps": 3,
    "lufs_review": [-18.0, -12.0], "lufs_fail": [-24.0, -9.0], "tp_review": -1.0, "tp_fail": -0.3,
    "silence_db": -70.0, "silence_min_s": 0.4,
    "voice_in_mix_db": 9.0,
    "sfx_tol_s": 0.10, "sfx_quiet_dbfs": -30.0, "sfx_clip_dbfs": -0.3, "sfx_missing_dbfs": -50.0, "sfx_mix_db": 6.0,
    "tr_hit": 0.7, "tr_review": 0.5, "whisper_model": "small", "sfx_pic_tol": 3,
}

# ---------------------------------------------------------------- helpers
def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, **kw)

def probe(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,r_frame_rate,duration,nb_frames:format=duration",
             "-of", "json", str(path)], text=True)
    j = json.loads(r.stdout or "{}"); out = {"v": None, "a": None, "dur": float(j.get("format", {}).get("duration", 0) or 0)}
    for s in j.get("streams", []):
        if s["codec_type"] == "video" and not out["v"]:
            n, d = s["r_frame_rate"].split("/"); out["v"] = {"w": s["width"], "h": s["height"], "fps": float(n) / float(d),
                                                             "dur": float(s.get("duration") or out["dur"])}
        if s["codec_type"] == "audio" and not out["a"]:
            out["a"] = {"dur": float(s.get("duration") or out["dur"])}
    return out

def decode_audio(path, ch=1):
    r = run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"])
    x = np.frombuffer(r.stdout, np.float32).copy()
    return x.reshape(-1, ch) if ch > 1 else x

def env_db(x, hop=0.01):
    n = int(SR * hop); m = len(x) // n
    if m == 0: return np.zeros(0)
    f = x[: m * n].reshape(m, n)
    return 20 * np.log10(np.sqrt((f.astype(np.float64) ** 2).mean(1)) + 1e-9)

def db(v): return 20 * np.log10(max(float(v), 1e-9))

def runs(mask):
    """[(start, end_inclusive)] of consecutive True."""
    m = np.asarray(mask, bool); out = []; i = 0; n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j + 1 < n and m[j + 1]: j += 1
            out.append((i, j)); i = j + 1
        else: i += 1
    return out

def merge(frames, gap=1):
    fr = sorted(set(int(f) for f in frames)); out = []
    for f in fr:
        if out and f - out[-1][1] <= gap: out[-1][1] = f
        else: out.append([f, f])
    return [tuple(r) for r in out]

class Gate:
    def __init__(self, cfg, fps, total, shots, thr):
        self.cfg, self.fps, self.total, self.shots, self.thr = cfg, fps, total, shots, thr
        self.checks = {}; self.look_at = []; self.waived = []
        qa = cfg.get("qa") or {}; self.waivers = qa.get("waive", [])
    def shot_at(self, f):
        for s in self.shots:
            if s["f0"] <= f < s["f1"]: return s["id"]
        return None
    def add(self, name, status, summary, items=None, **extra):
        items = items or []; kept = []
        for it in items:
            last = max(self.total - 1, 0); it["start_frame"] = min(it["start_frame"], last); it["end_frame"] = max(it["start_frame"], min(it["end_frame"], last))
            it.setdefault("shot", self.shot_at(it["start_frame"])); it["time_s"] = round(it["start_frame"] / self.fps, 3)
            w = self._waived(name, it)
            if w: self.waived.append({**it, "check": name, "waived_by": w}); continue
            kept.append(it)
        if items and not kept and status in ("review", "fail"): status, summary = "pass", f"{summary} (all {len(items)} item(s) waived)"
        self.checks[name] = {"status": status, "summary": summary, "items": kept, **extra}
        for it in kept: self.look_at.append({"start_frame": it["start_frame"], "end_frame": it["end_frame"], "time_s": it["time_s"],
                                             "check": name, "reason": it["reason"], "shot": it.get("shot"), "severity": it.get("severity", status)})
    def _waived(self, name, it):
        for w in self.waivers:
            if w.get("check") not in (None, name): continue
            if w.get("shot") and w["shot"] != it.get("shot"): continue
            fr = w.get("frames")
            if fr and not (it["start_frame"] <= fr[1] and it["end_frame"] >= fr[0]): continue
            if w.get("shot") or fr: return w.get("note", "waived")
        return None

def item(a, b, reason, severity=None, **kw):
    d = {"start_frame": int(a), "end_frame": int(b), "reason": reason}
    if severity: d["severity"] = severity
    d.update(kw); return d

def status_of(items, default="pass"):
    sev = [i.get("severity", "fail") for i in items]
    return "fail" if "fail" in sev else ("review" if "review" in sev else default)

# ---------------------------------------------------------------- scene table
def shot_table(cfg):
    fps = int(cfg.get("fps", 24)); t = 0; rows = []
    for s in cfg["shots"]:
        n = int(s["frames"])
        rows.append({"id": s["id"], "f0": t, "f1": t + n, "in": int(s.get("in", 0)), "cfg": s}); t += n
    return rows, t

def root_of(config_path, cfg): return os.path.dirname(os.path.abspath(config_path))
def rp(root, p): return p if os.path.isabs(p) else os.path.normpath(os.path.join(root, p))

# ---------------------------------------------------------------- video pass
def video_stats(path, w=320):
    pr = probe(path); v = pr["v"]; h = int(round(v["h"] * w / v["w"] / 2) * 2)
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-vf", f"scale={w}:{h}:flags=area,format=gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    sz = w * h; mean, p99, d1, d2 = [], [], [], []; prev = prev2 = None
    while True:
        b = p.stdout.read(sz)
        if len(b) < sz: break
        f = np.frombuffer(b, np.uint8).astype(np.float32)
        mean.append(float(f.mean())); p99.append(float(np.percentile(f, 99)))
        d1.append(float(np.abs(f - prev).mean()) if prev is not None else 0.0)
        d2.append(float(np.abs(f - prev2).mean()) if prev2 is not None else 0.0)
        prev2, prev = prev, f
    p.wait()
    return {"mean": np.array(mean), "p99": np.array(p99), "d1": np.array(d1), "d2": np.array(d2)}

def fade_frames(cfg, fps, n):
    fi, fo = float(cfg.get("fade_in", 0) or 0), float(cfg.get("fade_out", 0) or 0)
    a = int(np.ceil(fi * fps)) if fi > 0 else 0; b = int(np.ceil(fo * fps)) if fo > 0 else 0
    return a, b

def allowed_ranges(cfg, key): return [tuple(r) for r in (cfg.get("qa") or {}).get(key, [])]

def in_ranges(f, rs): return any(a <= f <= b for a, b in rs)

def check_length(g, vs, video, pr, cfg, size):
    items = []; T = g.thr; n = len(vs["mean"]); fps = g.fps
    if n != g.total: items.append(item(min(n, g.total), max(n, g.total) - 1 if max(n, g.total) else 0, f"video has {n} frames, scene.json has {g.total}", "fail"))
    if abs(pr["v"]["fps"] - fps) > 0.01: items.append(item(0, 0, f"video fps {pr['v']['fps']:.3f} != scene fps {fps}", "fail"))
    if size and [pr["v"]["w"], pr["v"]["h"]] != list(size): items.append(item(0, 0, f"video size {pr['v']['w']}x{pr['v']['h']} != scene {size[0]}x{size[1]}", "fail"))
    if not pr["a"]: items.append(item(0, max(n - 1, 0), "no audio stream", "fail"))
    else:
        dv, da = n / pr["v"]["fps"], pr["a"]["dur"]; d = abs(dv - da)
        if d > T["av_review_s"]:
            items.append(item(max(n - 1, 0), max(n - 1, 0), f"audio {da:.3f} s vs video {dv:.3f} s (diff {d:.3f} s)", "fail" if d > T["av_fail_s"] else "review"))
    g.add("length", status_of(items), f"{n} frames at {pr['v']['fps']:.2f} fps, scene.json {g.total}", items,
          metrics={"frames": n, "expected": g.total, "video_s": round(n / pr["v"]["fps"], 3), "audio_s": round(pr["a"]["dur"], 3) if pr["a"] else None},
          thresholds={k: T[k] for k in ("av_review_s", "av_fail_s")})

def check_black(g, vs, cfg):
    T = g.thr; n = len(vs["mean"]); fi, fo = fade_frames(cfg, g.fps, n)
    ok = allowed_ranges(cfg, "black_ok")
    for s in g.shots:
        if s["cfg"].get("black"): ok.append((s["f0"], s["f1"] - 1))
    ok += [(0, fi)] if fi else []; ok += [(n - fo - 1, n - 1)] if fo else []
    black = (vs["mean"] <= T["black_luma"]) & (vs["p99"] <= T["black_p99"])
    items = []
    for a, b in runs(black):
        fr = [f for f in range(a, b + 1) if not in_ranges(f, ok)]
        for a2, b2 in merge(fr): items.append(item(a2, b2, f"black frame(s) ({b2 - a2 + 1}) not in a fade or black_ok range", "fail"))
    if float(cfg.get("fade_out", 0) or 0) > 0 and n and not black[-1]:
        items.append(item(n - 1, n - 1, f"last frame is not black (luma {vs['mean'][-1]:.0f}) but fade_out is set", "fail"))
    g.add("black", status_of(items), f"{len(items)} unintended black range(s)" if items else "no unintended black frames", items,
          metrics={"black_frames": int(black.sum())}, thresholds={k: T[k] for k in ("black_luma", "black_p99")})

def check_frozen(g, vs, cfg):
    T = g.thr; d1 = vs["d1"]; n = len(d1); items = []; fi, fo = fade_frames(cfg, g.fps, n)
    skip = np.zeros(n, bool)
    for s in g.shots:
        if s["cfg"].get("hold"): skip[s["f0"]:s["f1"]] = True
    for a, b in allowed_ranges(cfg, "hold_ok"): skip[a:b + 1] = True
    frozen = (d1 < T["frozen_eps"]) & ~skip; frozen[0] = False
    for a, b in runs(frozen):
        a0 = a - 1  # the first identical frame belongs to the run
        L = b - a0 + 1
        if L >= T["frozen_review"]:
            items.append(item(a0, b, f"picture frozen for {L} frames ({L / g.fps:.2f} s)", "fail" if L >= T["frozen_fail"] else "review"))
    g.add("frozen", status_of(items), f"{len(items)} frozen run(s)" if items else "no frozen runs", items,
          thresholds={k: T[k] for k in ("frozen_eps", "frozen_review", "frozen_fail")})

def check_duplicates(g, vs, cfg):
    T = g.thr; d1 = vs["d1"]; items = []; dup = d1 < T["dup_eps"]; skip = [tuple(r) for r in (cfg.get("qa") or {}).get("hold_ok", [])]
    for s in g.shots[1:]:
        f = s["f0"]
        if dup[f] and not s["cfg"].get("hold") and not in_ranges(f, skip):
            items.append(item(f, f, f"first frame of {s['id']} is identical to the last frame of the previous shot", "fail"))
    for s in g.shots:  # voiced shots are time-warped on purpose (held frames), so only un-warped shots are judged
        a, b = s["f0"] + 1, s["f1"]
        if b - a < 12 or s["cfg"].get("hold") or s["cfg"].get("voice") or any(in_ranges(f, skip) for f in (a, b - 1)): continue
        m = dup[a:b]; frac = float(m.mean()); rs = [(x, y) for x, y in runs(m) if y - x + 1 <= 2]
        if len(rs) >= T["dup_min_count"] and frac <= T["dup_smooth_max_frac"]:
            for x, y in rs:
                items.append(item(a + x, a + y, f"duplicated frame in smooth motion ({s['id']}: {len(rs)} repeats, {frac:.1%} of frames)", "review"))
    g.add("duplicates", status_of(items), f"{len(items)} duplicate-frame item(s)" if items else "no unintended duplicate frames", items,
          thresholds={k: T[k] for k in ("dup_eps", "dup_smooth_max_frac")})

def check_picture_pops(g, vs, cfg):
    T = g.thr; d1, d2 = vs["d1"], vs["d2"]; n = len(d1); items = []; fi, fo = fade_frames(cfg, g.fps, n)
    cuts = {s["f0"] for s in g.shots}; ok = allowed_ranges(cfg, "flash_ok") + allowed_ranges(cfg, "black_ok")
    for s in g.shots:
        if s["cfg"].get("flash"): ok.append((s["f0"], s["f1"] - 1))
    jumps = []
    for i in range(1, n):
        if i in cuts or in_ranges(i, ok) or i <= fi or i >= n - fo - 1: continue
        lo, hi = max(1, i - 12), min(n, i + 13)
        ctx = np.concatenate([d1[lo:i], d1[i + 1:hi]]); med = float(np.median(ctx)) if len(ctx) else 0.0
        if d1[i] > max(T["jump_abs"], T["jump_ratio"] * med): jumps.append((i, float(d1[i]), med))
    # regular repeats (a clip animated on threes) are one stepped-motion item; an isolated jump is a fast move or a splice
    used = set()
    for k in range(len(jumps)):
        run_ = [jumps[k]]
        for j in jumps[k + 1:]:
            if j[0] - run_[-1][0] == (run_[1][0] - run_[0][0] if len(run_) > 1 else j[0] - run_[-1][0]) and j[0] - run_[-1][0] <= 6: run_.append(j)
            else: break
        if len(run_) >= T["step_min_jumps"] and run_[0][0] not in used:
            used.update(r[0] for r in run_)
            items.append(item(run_[0][0], run_[-1][0], f"stepped motion: {len(run_)} jumps every {run_[1][0] - run_[0][0]} frames (mean change {run_[0][1]:.0f}, between jumps {run_[0][2]:.1f})", "review"))
    for i, d, med in jumps:
        if i not in used: items.append(item(i, i, f"picture jump (mean change {d:.1f}, neighbours {med:.1f}) that is not a shot boundary: fast move or splice", "review"))
    for i in range(1, n - 1):
        if in_ranges(i, ok) or in_ranges(i + 1, ok) or i < fi or i >= n - fo - 2: continue
        if d1[i] > T["pop_diff"] and d1[i + 1] > T["pop_diff"] and d2[i + 1] < T["pop_ratio"] * min(d1[i], d1[i + 1]):
            items.append(item(i, i, f"one-frame pop: frame {i} differs from both neighbours, which match each other", "fail"))
    g.add("picture_pops", status_of(items), f"{len(items)} pop/jump(s)" if items else "no unplanned jumps or one-frame pops", items,
          thresholds={k: T[k] for k in ("pop_diff", "jump_abs", "jump_ratio", "pop_ratio")})

# ---------------------------------------------------------------- audio pass
def impulse_ratio(x, w=96):
    """|second difference| over the local RMS of the second difference (+-w samples, the centre +-2 excluded): large only for a
    single-sample discontinuity (click), not for sibilants, plosives or noise."""
    d2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2]).astype(np.float64); c = np.concatenate([[0], np.cumsum(d2 ** 2)]); n = len(d2); i = np.arange(n)
    tot = c[np.clip(i + w + 1, 0, n)] - c[np.clip(i - w, 0, n)]; inner = c[np.clip(i + 3, 0, n)] - c[np.clip(i - 2, 0, n)]
    cnt = (np.clip(i + w + 1, 0, n) - np.clip(i - w, 0, n)) - (np.clip(i + 3, 0, n) - np.clip(i - 2, 0, n))
    loc = np.sqrt(np.maximum(tot - inner, 0) / np.maximum(cnt, 1)) + 1e-5
    return d2, d2 / loc

def check_audio_pops(g, x, cfg, dlg_env=None):
    T = g.thr; fps = g.fps; items = []; d2, ratio = impulse_ratio(x); n = len(d2); ok = allowed_ranges(cfg, "audio_ok")
    bad = (ratio > T["click_ratio"]) & (d2 > T["click_abs_global"]); idx = np.nonzero(bad)[0]; cutset = set()
    for s in g.shots[1:]:
        c = int(round(s["f0"] / fps * SR))
        if c < SR // 4 or c + SR // 4 > n or in_ranges(s["f0"], ok): continue
        seg = slice(c - 144, c + 144); k = int(np.argmax(ratio[seg])); r = float(ratio[seg][k]); a = float(d2[seg][k])
        if r > T["cut_click_ratio"] and a > T["click_abs"]:
            items.append(item(s["f0"], s["f0"], f"audio click at the cut into {s['id']} (step {a:.2f}, {r:.0f}x the surrounding)", "fail")); cutset.add(s["f0"])
        pre, post = env_db(x[c - 2400:c], 0.05), env_db(x[c:c + 2400], 0.05)
        near_dlg = dlg_env is not None and dlg_env[max(0, int(c / SR * 100) - 15):int(c / SR * 100) + 15].max(initial=-120) > -50
        if len(pre) and len(post) and not near_dlg and max(pre[-1], post[0]) > -35 and abs(post[0] - pre[-1]) > T["cut_level_jump_db"]:
            items.append(item(s["f0"], s["f0"], f"audio level jumps {post[0] - pre[-1]:+.0f} dB across the cut into {s['id']} (no dialogue there)", "review"))
    last = -10 ** 9
    for k in idx:
        if k - last < 480: continue
        last = k; fr = int(k / SR * fps)
        if fr in cutset or in_ranges(fr, ok): continue
        items.append(item(fr, fr, f"audio click at {k / SR:.3f} s (step {d2[k]:.2f}, {ratio[k]:.0f}x the surrounding)", "review"))
    g.add("audio_pops", status_of(items), f"{len(items)} audio pop item(s)" if items else "no clicks at cuts or elsewhere", items,
          thresholds={k: T[k] for k in ("click_abs", "click_abs_global", "click_ratio", "cut_click_ratio", "cut_level_jump_db")})

def loudness(video):
    r = run(["ffmpeg", "-nostats", "-i", str(video), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], text=True)
    s = r.stderr.split("Summary:")[-1]
    I = re.search(r"I:\s+(-?[\d.]+) LUFS", s); P = re.search(r"Peak:\s+(-?[\d.]+) dBFS", s); L = re.search(r"LRA:\s+([\d.]+) LU", s)
    return (float(I.group(1)) if I else None, float(P.group(1)) if P else None, float(L.group(1)) if L else None)

def check_loudness(g, x2, video, n_frames):
    T = g.thr; items = []; I, P, L = loudness(video); last = max(n_frames - 1, 0)
    if I is None: items.append(item(0, last, "could not measure loudness", "review"))
    else:
        lo, hi = T["lufs_review"]; flo, fhi = T["lufs_fail"]
        if I < flo or I > fhi: items.append(item(0, last, f"integrated loudness {I:.1f} LUFS is outside {flo}..{fhi}", "fail"))
        elif I < lo or I > hi: items.append(item(0, last, f"integrated loudness {I:.1f} LUFS is outside {lo}..{hi}", "review"))
    if P is not None and P > T["tp_review"]:
        k = int(np.abs(x2).max(1).argmax()); fr = int(k / SR * g.fps)
        items.append(item(fr, fr, f"true peak {P:.1f} dBTP (limit {T['tp_review']})", "fail" if P > T["tp_fail"] else "review"))
    mono = np.abs(x2).max(1); cl = merge(np.nonzero(mono >= 0.999)[0] / SR * g.fps, gap=1)
    clipped = int((mono >= 0.999).sum())
    for a, b in cl:
        if clipped >= 3: items.append(item(a, b, "samples at full scale (clipping)", "fail"))
    g.add("loudness", status_of(items), f"{I:.1f} LUFS, true peak {P:.1f} dBTP, LRA {L:.1f} LU" if I is not None else "unmeasured", items,
          metrics={"lufs": I, "true_peak_dbtp": P, "lra": L, "clipped_samples": clipped},
          thresholds={k: T[k] for k in ("lufs_review", "lufs_fail", "tp_review", "tp_fail")})

def build_dialogue_stem(g, cfg, root, T_s):
    """Voice WAVs placed exactly as assemble_scene.py places them (shot start + offset, voice_gain_db). Returns (mono array, placements)."""
    gain = 10 ** (float(cfg.get("voice_gain_db", 4)) / 20); n = int(round(T_s * SR)); out = np.zeros(n, np.float32); pl = []
    for s in g.shots:
        v = s["cfg"].get("voice")
        if not v: continue
        wav = rp(root, v["wav"])
        if not os.path.isfile(wav): pl.append({"id": s["id"], "missing": wav}); continue
        x = decode_audio(wav) * gain; off = s["f0"] / g.fps + float(v.get("offset", 0)); k = int(round(off * SR))
        if k < 0: x = x[-k:]; k = 0
        seg = x[: max(0, n - k)]; out[k:k + len(seg)] += seg
        pl.append({"id": s["id"], "start_s": off, "len_s": len(x) / SR, "x": x, "k": k, "line": s["cfg"].get("line"), "f0": s["f0"], "f1": s["f1"]})
    return out, pl

def write_wav(path, x):
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", "pcm_s16le", str(path)],
                       input=np.clip(x, -1, 1).astype(np.float32).tobytes())
    return p.returncode == 0

def check_silent_gaps(g, mix, stem, pl, cfg):
    T = g.thr; items = []; e = env_db(mix); fps = g.fps; fi, fo = float(cfg.get("fade_in", 0) or 0), float(cfg.get("fade_out", 0) or 0)
    dur = len(mix) / SR; lo, hi = fi + 0.1, dur - fo - 0.1
    wins = []
    for p in pl:
        if "x" not in p: continue
        ee = env_db(p["x"]); act = ee > max(ee.max() - 30, -55) if len(ee) else np.zeros(0, bool)
        for a, b in runs(act):
            if b - a >= 15: wins.append((p["id"], p["k"] / SR + a * 0.01, p["k"] / SR + (b + 1) * 0.01))
    for a, b in runs(e < T["silence_db"]):
        t0, t1 = a * 0.01, (b + 1) * 0.01
        if t1 - t0 < T["silence_min_s"] or t0 < lo and t1 < lo or t0 > hi: continue
        inside = [w for w in wins if w[1] < t1 and w[2] > t0]
        items.append(item(int(t0 * fps), int(t1 * fps), f"mix silent for {t1 - t0:.2f} s" + (f" where {inside[0][0]} speaks" if inside else ""), "fail" if inside else "review"))
    worst = []
    for sid, t0, t1 in wins:
        i0, i1 = int(t0 * 100), int(t1 * 100)
        if i1 > len(e): continue
        sm = env_db(stem)[i0:i1]
        if len(sm) < 5: continue
        d = 10 * np.log10((10 ** (sm / 10)).mean()) - 10 * np.log10((10 ** (e[i0:i1] / 10)).mean())
        if d > T["voice_in_mix_db"]:
            items.append(item(int(t0 * fps), int(t1 * fps), f"dialogue of {sid} is {d:.0f} dB quieter in the mix than its placed WAV (missing or wrong place)", "fail"))
    g.add("silent_gaps", status_of(items), f"{len(items)} silent-gap/missing-dialogue item(s)" if items else f"no dead air; dialogue present in {len(wins)} spoken stretches", items,
          thresholds={k: T[k] for k in ("silence_db", "silence_min_s", "voice_in_mix_db")})

def check_sfx(g, mix, cfg, root):
    T = g.thr; sf = cfg.get("sfx") or {}; items = []; cues_path = sf.get("cues")
    if not cues_path: return g.add("sfx", "pass", "no sfx.cues in scene.json (nothing to check)", [], skipped=True)
    cp = rp(root, cues_path)
    if not os.path.isfile(cp): return g.add("sfx", "fail", f"cue sheet missing: {cues_path}", [item(0, 0, f"cue sheet missing: {cues_path}", "fail")])
    sheet = json.load(open(cp)); t_start = float(sheet.get("start", 0))   # cue "t" is on the episode timeline; make_sfx.py's stem starts at "start"
    cues = cut_cues(g, sheet); fps = g.fps; dur = len(mix) / SR
    if not sf.get("path"):
        items.append(item(0, 0, "sfx.cues is set but sfx.path (the stem) is not: the cues never reach the mix", "fail"))
        return g.add("sfx", "fail", "no sfx stem in the scene", items)
    sp = rp(root, sf["path"])
    if not os.path.isfile(sp):
        items.append(item(0, 0, f"sfx stem missing: {sf['path']}", "fail")); return g.add("sfx", "fail", "sfx stem missing", items)
    st = decode_audio(sp, 2); st = st * 10 ** (float(sf.get("gain_db", 0)) / 20); mono = np.abs(st).max(1); es = env_db(mono, 0.005)
    em = env_db(mix, 0.005); rows = []; mg = float(cfg.get("master_gain_db", -1.5))
    cues = sorted(cues, key=lambda c: float(c["t"]))
    for k, c in enumerate(cues):
        t, d = float(c["t"]), float(c.get("dur", 0.5)); cid = c.get("id", "?"); fr = int(round(t * fps)); fr1 = int(round((t + d) * fps))
        if t + 0.05 > dur: items.append(item(min(fr, g.total - 1), min(fr1, g.total - 1), f"cue {cid} at {t:.2f} s is past the end of the cut", "fail")); continue
        # this cue's own window: from the end of the previous cue (at most 0.4 s early) to the start of the next one
        prev_end = max((float(q["t"]) + float(q.get("dur", 0.5)) for q in cues[:k]), default=0.0)
        nxt = min((float(q["t"]) for q in cues[k + 1:] if float(q["t"]) > t), default=1e9)
        w0 = min(t - T["sfx_tol_s"], max(t - 0.4, prev_end)); w1 = min(t + d + 0.1, nxt - 0.01 if nxt - 0.01 > t + T["sfx_tol_s"] else t + T["sfx_tol_s"])
        a, b = max(0, int(w0 / 0.005)), int(w1 / 0.005); seg = es[a:b]
        if not len(seg): continue
        pk = db(mono[int(max(0, w0) * SR):int(w1 * SR)].max()); row = {"id": cid, "t": t, "peak_dbfs": round(pk, 1)}
        if pk < T["sfx_missing_dbfs"]:
            items.append(item(fr, fr1, f"cue {cid}: nothing audible in the SFX stem at {t:.2f} s (peak {pk:.0f} dBFS)", "fail")); rows.append(row); continue
        if pk < T["sfx_quiet_dbfs"]:
            items.append(item(fr, fr1, f"cue {cid}: near-silent (peak {pk:.1f} dBFS, limit {T['sfx_quiet_dbfs']})", "fail"))
        if pk >= T["sfx_clip_dbfs"]:
            items.append(item(fr, fr1, f"cue {cid}: clipping (peak {pk:.2f} dBFS)", "fail"))
        win = mono[int(max(0, w0) * SR):int(w1 * SR)]; sync = c.get("sync", "onset")   # same onset rule as make_sfx.py: first sample above peak - 40 dB
        if sync == "peak": at = max(0, w0) + int(np.argmax(win)) / SR; kind = "peak"
        else:
            at = max(0, w0) + int(np.argmax(win > win.max() * 10 ** (-40 / 20))) / SR; kind = "onset"
            if isinstance(sync, (int, float)): at += float(sync)
            else: at += 0.005
        row.update(found_s=round(at, 3), kind=kind); err = at - t
        if abs(err) > T["sfx_tol_s"]:
            items.append(item(fr, fr1, f"cue {cid}: {kind} at {at:.2f} s, cue sheet says {t:.2f} s ({err:+.2f} s)", "fail"))
        i0, i1 = int(t / 0.005), int((t + d) / 0.005)
        if i1 > i0 and i1 <= len(em):
            ps = 10 * np.log10((10 ** (es[i0:i1] / 10)).mean()); pm = 10 * np.log10((10 ** (em[i0:i1] / 10)).mean())
            row["mix_minus_stem_db"] = round(pm - ps, 1)
            if pm < ps + mg - T["sfx_mix_db"]:
                items.append(item(fr, fr1, f"cue {cid}: the final mix is {ps + mg - pm:.0f} dB quieter than the SFX stem here (cue not in the mix)", "fail"))
        rows.append(row)
    g.add("sfx", status_of(items), f"{len(cues)} cue(s) checked, {len({i['reason'].split(':')[0] for i in items})} with problems" if items else f"{len(cues)} cue(s): present at their time, none clipped or near-silent", items,
          metrics={"cues": rows}, thresholds={k: T[k] for k in ("sfx_tol_s", "sfx_quiet_dbfs", "sfx_clip_dbfs", "sfx_missing_dbfs", "sfx_mix_db")})

def cut_cues(g, sheet):
    """Cues on the cut's timeline (seconds from frame 0): anchored cues via shot + frame, else t - sheet start."""
    t_start = float(sheet.get("start", 0)); f0 = {s["id"]: s["f0"] for s in g.shots}; out = []
    for c in sheet.get("cues", []):
        if c.get("shot") is not None and c.get("frame") is not None and c["shot"] in f0: out.append({**c, "t": (f0[c["shot"]] + int(c["frame"])) / g.fps})
        elif "t" in c: out.append({**c, "t": float(c["t"]) - t_start})
    return out

def check_sfx_picture(g, video, cfg, root):
    sf = cfg.get("sfx") or {}
    if not sf.get("cues") or not os.path.isfile(rp(root, sf["cues"])): return g.add("sfx_picture", "pass", "no cue sheet (nothing to check)", [], skipped=True)
    cues = [c for c in cut_cues(g, json.load(open(rp(root, sf["cues"])))) if c.get("layer", "hard") == "hard" and c.get("picture", True)]
    if not cues: return g.add("sfx_picture", "pass", "no hard (contact) cues to check", [], skipped=True)
    sys.path[:0] = [HERE, os.path.normpath(os.path.join(HERE, "..", "..", "anime-studio-comic-page-to-anime-scene", "scripts"))]; import spot_sfx as sp
    m, L = sp.motion(sp.gray_frames(video)); ev = []
    for s in g.shots:
        ev += [s["f0"] + e["frame"] for e in sp.events(m, L, s["f0"], min(s["f1"], len(m)), 99)]
        ev.append(s["f0"])   # a hit on the cut itself is in sync with the picture
    tol = int(g.thr["sfx_pic_tol"]); items = []; rows = []
    for c in cues:
        f = int(round(c["t"] * g.fps)); near = min(ev, key=lambda e: abs(e - f)) if ev else None; off = None if near is None else near - f
        rows.append({"id": c.get("id"), "frame": f, "nearest_event": near, "off_frames": off})
        if off is None or abs(off) > tol:
            items.append(item(max(0, f - tol), f + tol, f"cue {c.get('id')}: no motion event within {tol} frames of frame {f}" + (f" (nearest {off:+d})" if off is not None else "")
                              + "; check the contact frame, or mark the cue \"picture\": false if the sound is off-screen", "review"))
    g.add("sfx_picture", status_of(items), f"{len(cues) - len(items)}/{len(cues)} hard cue(s) on a motion event (+-{tol} frames)", items, metrics={"cues": rows},
          thresholds={"sfx_pic_tol": tol})

def check_transcript(g, cfg, stem, pl):
    T = g.thr; sys.path.insert(0, HERE); import transcribe_check as tc
    exp = [p for p in pl if "x" in p and p.get("line")]
    if not exp: return g.add("transcript", "pass", "no spoken lines with a voice WAV", [], skipped=True)
    import tempfile
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False); tmp.close()
    if not write_wav(tmp.name, stem): return g.add("transcript", "review", "could not write the dialogue stem", [item(0, 0, "dialogue stem write failed", "review")])
    audio = tc.load_audio(__import__("pathlib").Path(tmp.name)); os.unlink(tmp.name)
    segs = tc.transcribe(audio, T["whisper_model"], cfg.get("language", "en")); items = []; rows = []
    for p in exp:
        end = p["start_s"] + p["len_s"]; heard = tc.heard_in_window(segs, p["start_s"], end); sc = tc.coverage(p["line"], heard); retried = False
        if sc < T["tr_hit"]:  # Whisper is not deterministic and drops short lines in a long file: ask again on the line's own stretch
            i0, i1 = max(0, int((p["start_s"] - 1.5) * 16000)), int((end + 1.5) * 16000)
            seg2 = tc.transcribe(audio[i0:i1], T["whisper_model"], cfg.get("language", "en")); retried = True
            h2 = tc.heard_in_window(seg2, p["start_s"] - i0 / 16000, end - i0 / 16000); s2 = tc.coverage(p["line"], h2)
            if s2 > sc: heard, sc = h2, s2
        short = len(re.findall(r"\w+", p["line"])) <= 2 or p["len_s"] < 1.2; wide = False
        if sc < T["tr_hit"] and short:   # short lines: the line's stretch of the stem, 0.6 s either side, 0.5 s of silence in front
            i0, i1 = max(0, int((p["start_s"] - 0.6) * 16000)), int((end + 0.6) * 16000)
            seg3 = tc.transcribe(np.concatenate([np.zeros(8000, audio.dtype), audio[i0:i1]]), T["whisper_model"], cfg.get("language", "en")); wide = True
            h3 = " ".join(x["text"] for x in seg3).strip(); s3 = tc.coverage(p["line"], h3)
            if s3 > sc: heard, sc = h3, s3
        rows.append({"id": p["id"], "coverage": round(sc, 2), "heard": heard, "retried": retried, "wide_retry": wide, "short_line": short})
        if sc < T["tr_hit"]:
            sev = "review" if (sc >= T["tr_review"] or short) else "fail"
            items.append(item(p["f0"], p["f1"] - 1, f"{p['id']}: dialogue stem heard \"{heard or '(nothing)'}\" ({sc:.0%} of the line)" + (" (very short line: Whisper often misses these)" if short and sc < T["tr_review"] else ""), sev))
    g.add("transcript", status_of(items), f"{len(exp) - len(items)}/{len(exp)} lines heard on the dialogue stem" , items, metrics={"lines": rows},
          thresholds={k: T[k] for k in ("tr_hit", "tr_review", "whisper_model")}, note="run on the dialogue stem, not the mix (Whisper hallucinates on SFX)")

# ---------------------------------------------------------------- external checkers
def fresh(path, ref): return os.path.isfile(path) and os.path.getmtime(path) >= os.path.getmtime(ref)

def check_sync(g, a, cfg):
    out = a.out + "_sync"; fj = out + ".failures.json"; cmd = [sys.executable, os.path.join(HERE, "sync_check.py"), "scene", "--config", a.config, "--out", out]
    if a.video: cmd += ["--video", a.video]
    if not (a.reuse and a.video and fresh(fj, a.video)):
        r = run(cmd, text=True)
        if r.returncode not in (0, 1, 2) or not os.path.isfile(fj):
            return g.add("sync", "review", "sync_check.py did not run", [item(0, 0, "sync_check.py error: " + (r.stderr or r.stdout)[-300:], "review")])
    j = json.load(open(fj)); items = []
    try: casc = json.load(open(out + ".json")).get("cascade")
    except (OSError, ValueError): casc = None
    if not casc:
        items.append(item(0, 0, "sync_check could not find the anime face cascade (models/lbpcascade_animeface.xml; run setup_envs.sh or set ANIME_FACE_CASCADE): "
                                "it searched whole frames, so its verdicts are unreliable", "review"))
    for f in j.get("failures", []):
        items.append(item(f.get("start_frame", 0), f.get("end_frame", f.get("start_frame", 0)), f"{f['id']}: {f['reason']}" + (f" (suggested offset {f['suggested_offset']})" if f.get("suggested_offset") is not None and f["verdict"] == "fail" else ""),
                          "fail" if f["verdict"] == "fail" else "review", shot=f["id"]))
    c = j.get("counts", {})
    g.add("sync", status_of(items), "lips vs audio: " + ", ".join(f"{k} {v}" for k, v in c.items()), items, metrics=c, report=fj)

def local_to_cut(s, frame): return s["f0"] + int(frame) - s["in"]

def check_viseme(g, a, cfg, root):
    items = []; n = 0
    for s in g.shots:
        v = s["cfg"].get("viseme")
        if not v: continue
        n += 1; comp = rp(root, v.get("comp", s["cfg"]["src"])); outj = rp(root, v.get("out", os.path.splitext(comp)[0] + "_qa_align.json"))
        if not (a.reuse and fresh(outj, comp)):
            cmd = [sys.executable, os.path.join(HERE, "viseme_lipsync.py"), "check", "--clip", rp(root, v["clip"]), "--comp", comp, "--frame", str(v.get("frame", 0)),
                   "--box", v["box"], "--plates", rp(root, v["plates"]), "--out", outj]
            if v.get("debug"): cmd += ["--debug", rp(root, v["debug"])]
            r = run(cmd, text=True)
            if not os.path.isfile(outj):
                items.append(item(s["f0"], s["f1"] - 1, f"{s['id']}: viseme check did not run: {(r.stderr or r.stdout)[-200:]}", "review")); continue
        rep = json.load(open(outj))
        frames = [f for f in rep.get("failing_frames", []) if s["in"] <= f < s["in"] + (s["f1"] - s["f0"])]
        reasons = sorted(rep.get("by_reason", {}).keys())
        for x, y in merge(frames):
            items.append(item(local_to_cut(s, x), local_to_cut(s, y), f"{s['id']}: mouth/face alignment fails ({', '.join(reasons)})", "fail", shot=s["id"]))
    if not n: return g.add("viseme", "pass", "no shots marked \"viseme\"", [], skipped=True)
    g.add("viseme", status_of(items), f"{n} viseme shot(s): {len(items)} failing range(s)" if items else f"{n} viseme shot(s) aligned", items)

def check_composite(g, a, cfg, root):
    items = []; n = 0
    for s in g.shots:
        c = s["cfg"].get("composite")
        if not c: continue
        n += 1; spec = rp(root, c["spec"]); comp = rp(root, c.get("comp", s["cfg"]["src"])); tag = rp(root, c.get("out", os.path.splitext(comp)[0] + "_qa"))
        p1, p2 = tag + "_path.json", tag + "_composite.json"
        if not (a.reuse and fresh(p1, comp) and fresh(p2, comp)):
            cmd = [sys.executable, os.path.join(HERE, "check_path_motion.py"), spec, "--offset", str(c.get("offset", 0)), "--out", p1]
            if c.get("layer"): cmd += ["--layer", rp(root, c["layer"])]
            else: cmd += ["--video", comp] + (["--reference", rp(root, c["clean"])] if c.get("clean") else [])
            if c.get("untimed"): cmd += ["--untimed"]
            run(cmd, text=True)
            cmd = [sys.executable, os.path.join(HERE, "check_composite.py"), spec, "--base", rp(root, c["base"]), "--out", p2, "--comp", comp]
            if c.get("clean"): cmd += ["--clean", rp(root, c["clean"])]
            if c.get("layer"): cmd += ["--layer", rp(root, c["layer"])]
            run(cmd, text=True)
        for p, label in ((p1, "path"), (p2, "composite")):
            if not os.path.isfile(p): items.append(item(s["f0"], s["f1"] - 1, f"{s['id']}: check_{label} did not run", "review")); continue
            rep = json.load(open(p)); res = str(rep.get("result", "")).upper()
            fl = rep.get("failing", [])
            if res == "PASS" and not fl: continue
            by = {}
            for f in fl: by.setdefault(f["check"], []).append(f["frame"])
            for chk, frs in by.items():
                for x, y in merge(frs):
                    items.append(item(local_to_cut(s, x), local_to_cut(s, y), f"{s['id']}: {label} check '{chk}' fails ({fl[[f['check'] for f in fl].index(chk)]['reason']})", "fail", shot=s["id"]))
            if not fl: items.append(item(s["f0"], s["f1"] - 1, f"{s['id']}: {label} check reports {res}", "fail", shot=s["id"]))
    if not n: return g.add("composite", "pass", "no shots marked \"composite\"", [], skipped=True)
    g.add("composite", status_of(items), f"{n} composited shot(s): {len(items)} failing range(s)" if items else f"{n} composited shot(s) on their path", items)

def check_locomotion(g, a, cfg, root):
    items = []; n = 0
    for s in g.shots:
        loc = s["cfg"].get("locomotion")
        if not loc: continue
        n += 1
        lmode = loc if isinstance(loc, str) else loc.get("mode", "run")
        clip = rp(root, s["cfg"]["src"])
        outp = f"{a.out}_{s['id']}_locomotion"
        outj = outp + ".json"
        if not (a.reuse and fresh(outj, clip)):
            cmd = [sys.executable, os.path.join(HERE, "check_locomotion.py"), "--video", clip, "--mode", lmode, "--out", outp]
            if isinstance(loc, dict) and loc.get("bbox"):
                bb = loc["bbox"]
                cmd += ["--bbox", ",".join(map(str, bb)) if isinstance(bb, (list, tuple)) else str(bb)]
            if isinstance(loc, dict) and loc.get("ground_y") is not None:
                cmd += ["--ground-y", str(loc["ground_y"])]
            r = run(cmd, text=True)
            if not os.path.isfile(outj):
                items.append(item(s["f0"], s["f1"] - 1, f"{s['id']}: check_locomotion did not run: {(r.stderr or r.stdout)[-200:]}", "review", shot=s["id"]))
                continue
        rep = json.load(open(outj))
        for it in rep.get("items", []):
            f0 = max(s["f0"], local_to_cut(s, it["start_frame"]))
            f1 = min(s["f1"] - 1, local_to_cut(s, it["end_frame"]))
            if f0 <= f1:
                items.append(item(f0, f1, f"{s['id']} ({lmode}): {it['reason']}", it.get("severity", "review"), shot=s["id"]))
    if not n: return g.add("locomotion", "pass", "no shots marked \"locomotion\"", [], skipped=True)
    g.add("locomotion", status_of(items), f"{n} locomotion shot(s): {len(items)} flagged range(s)" if items else f"{n} locomotion shot(s) grounded", items)

def check_gaze(g, a, cfg, root):
    items = []; n = 0
    for s in g.shots:
        gz = s["cfg"].get("gaze")
        if not gz: continue
        n += 1
        gmode = gz if isinstance(gz, str) else gz.get("mode", "mutual")
        clip = rp(root, s["cfg"]["src"])
        outp = f"{a.out}_{s['id']}_gaze"
        outj = outp + ".json"
        if not (a.reuse and fresh(outj, clip)):
            cmd = [sys.executable, os.path.join(HERE, "check_gaze.py"), "--video", clip, "--mode", gmode, "--out", outp]
            if isinstance(gz, dict) and gz.get("target"):
                tg = gz["target"]
                cmd += ["--target", ",".join(map(str, tg)) if isinstance(tg, (list, tuple)) else str(tg)]
            if isinstance(gz, dict) and gz.get("eyes"):
                cmd += ["--eyes", rp(root, gz["eyes"])]
            r = run(cmd, text=True)
            if not os.path.isfile(outj):
                items.append(item(s["f0"], s["f1"] - 1, f"{s['id']}: check_gaze did not run: {(r.stderr or r.stdout)[-200:]}", "review", shot=s["id"]))
                continue
        rep = json.load(open(outj))
        for it in rep.get("items", []):
            f0 = max(s["f0"], local_to_cut(s, it["start_frame"]))
            f1 = min(s["f1"] - 1, local_to_cut(s, it["end_frame"]))
            if f0 <= f1:
                items.append(item(f0, f1, f"{s['id']} ({gmode}): {it['reason']}", it.get("severity", "review"), shot=s["id"]))
    if not n: return g.add("gaze", "pass", "no shots marked \"gaze\"", [], skipped=True)
    g.add("gaze", status_of(items), f"{n} gaze shot(s): {len(items)} flagged range(s)" if items else f"{n} gaze shot(s) on eye-line", items)

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True); ap.add_argument("--video"); ap.add_argument("--out", required=True)
    ap.add_argument("--skip", default="", help="comma list of checks to skip: " + ",".join(CHECKS))
    ap.add_argument("--only", default="", help="comma list: run only these checks")
    ap.add_argument("--reuse", action="store_true", help="reuse sync/viseme/composite results newer than the video")
    ap.add_argument("--set", action="append", default=[], help="override a threshold, e.g. --set frozen_review=24")
    a = ap.parse_args(); t0 = time.time()
    cfg = json.load(open(a.config)); root = root_of(a.config, cfg); fps = int(cfg.get("fps", 24)); shots, total = shot_table(cfg)
    thr = {**DEFAULTS, **(cfg.get("qa") or {}).get("thresholds", {})}
    for kv in a.set: k, v = kv.split("=", 1); thr[k] = json.loads(v)
    skip = set(x for x in a.skip.split(",") if x); only = set(x for x in a.only.split(",") if x)
    want = lambda n: n not in skip and (not only or n in only)
    for n in skip | only:
        if n not in CHECKS: sys.exit(f"unknown check {n}; choose from {','.join(CHECKS)}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    g = Gate(cfg, fps, total, shots, thr)
    if a.video and not os.path.isfile(a.video): sys.exit(f"missing video {a.video}")
    if a.video:
        pr = probe(a.video)
        if not pr["v"]: sys.exit("no video stream")
        need_v = any(want(n) for n in ("length", "black", "frozen", "duplicates", "picture_pops"))
        vs = video_stats(a.video) if need_v else None
        if vs is not None:
            if want("length"): check_length(g, vs, a.video, pr, cfg, cfg.get("size"))
            if want("black"): check_black(g, vs, cfg)
            if want("frozen"): check_frozen(g, vs, cfg)
            if want("duplicates"): check_duplicates(g, vs, cfg)
            if want("picture_pops"): check_picture_pops(g, vs, cfg)
        need_a = any(want(n) for n in ("audio_pops", "loudness", "silent_gaps", "sfx", "sfx_picture"))
        if need_a and pr["a"]:
            x2 = decode_audio(a.video, 2); mono = x2.mean(1); nf = len(vs["mean"]) if vs is not None else total
            stem, pl = build_dialogue_stem(g, cfg, root, len(mono) / SR)
            if want("audio_pops"): check_audio_pops(g, mono, cfg, env_db(stem))
            if want("loudness"): check_loudness(g, x2, a.video, nf)
            if want("silent_gaps"): check_silent_gaps(g, mono, stem, pl, cfg)
            if want("sfx"): check_sfx(g, mono, cfg, root)
            if want("sfx_picture"): check_sfx_picture(g, a.video, cfg, root)
        elif need_a:
            g.add("audio", "fail", "no audio stream", [item(0, 0, "no audio stream", "fail")])
    if want("transcript"):
        stem, pl = build_dialogue_stem(g, cfg, root, total / fps)
        check_transcript(g, cfg, stem, pl)
    if want("sync") and any(s["cfg"].get("voice") for s in shots): check_sync(g, a, cfg)
    if want("viseme"): check_viseme(g, a, cfg, root)
    if want("composite"): check_composite(g, a, cfg, root)
    if want("locomotion"): check_locomotion(g, a, cfg, root)
    if want("gaze"): check_gaze(g, a, cfg, root)
    sts = [c["status"] for c in g.checks.values()]
    overall = "fail" if "fail" in sts else ("review" if "review" in sts else "pass")
    g.look_at.sort(key=lambda r: (r["start_frame"], r["check"]))
    rep = {"title": cfg.get("title"), "video": a.video, "config": a.config, "fps": fps, "frames": total, "overall": overall, "pass": overall == "pass",
           "seconds": round(time.time() - t0, 1), "checks": g.checks, "look_at": g.look_at, "waived": g.waived}
    json.dump(rep, open(a.out + ".json", "w"), indent=1, default=float)
    md = [f"# QA gate: {overall.upper()}", f"`{a.video or a.config}`, {total} frames at {fps} fps, run in {rep['seconds']} s", "",
          "| check | status | summary |", "|---|---|---|"]
    md += [f"| {k} | {v['status']} | {v['summary']} |" for k, v in g.checks.items()]
    md += ["", f"## Look at ({len(g.look_at)})"] + ([f"- frames {r['start_frame']}-{r['end_frame']} ({r['time_s']:.2f} s) `{r['check']}`: {r['reason']}" for r in g.look_at] or ["- nothing"])
    if g.waived: md += ["", f"## Waived ({len(g.waived)})"] + [f"- frames {r['start_frame']}-{r['end_frame']} `{r['check']}`: {r['reason']} ({r['waived_by']})" for r in g.waived]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print(f"QA_GATE {overall.upper()}: {len(g.look_at)} range(s) to look at -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]

if __name__ == "__main__":
    sys.exit(main())
