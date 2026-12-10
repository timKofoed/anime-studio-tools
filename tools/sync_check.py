#!/usr/bin/env python3
"""Automatic lip-sync check: find the moving mouth, correlate it with the speech envelope, verdict per section.

    sync_check.py clip shots_ls/s3.mp4 --audio lines/l3.wav --offset 0.36      # one shot + its voice line
    sync_check.py clip shots/s3.mp4                                            # a clip with its own audio
    sync_check.py scene --config scene.json --out work/sync/sections           # every voiced shot (src + voice)
    sync_check.py scene --config scene.json --video final/scene.mp4 --out work/sync/final   # the finished cut

How: per frame, motion inside small cells of the face region (anime face cascade, else the whole frame), with
camera motion removed by phase correlation. The speech envelope (250-4000 Hz loudness per video frame) is
cross-correlated with each candidate cell's motion over lags of +-1.5 s; the cell with the sharpest peak is the
mouth. offset_s > 0 means the AUDIO LEADS the mouth (sound comes first); < 0 means the mouth moves first.
Verdict: approved  |offset| <= --tol (default 0.125 s = 3 frames) and the peak is clear,
         fail      |offset| > --tol, peak r >= --min-r and clearly better than the r at zero lag,
         review    weak or ambiguous signal (short line, hidden mouth, several people talking),
         n/a       no voice, or "vo": true / "sync_check": false on the shot (voice-over, speaker off screen).
Writes <out>.json (all numbers), <out>.md (one line per section) and <out>.failures.json (machine-readable:
overall pass|review|fail, counts, and for each failing/review section its id, start_s/end_s and start_frame/end_frame of
the speech in the checked video, reason, offset, suggested_offset). Last stdout line: SYNC_CHECK PASS|REVIEW|FAIL: ids@ranges.
Exit code 0 pass, 1 any fail, 2 review only.
"""
import argparse, json, os, subprocess, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
CASCADE_CANDIDATES = [os.environ.get("ANIME_FACE_CASCADE", ""),
                      os.path.join(os.environ.get("ANIME_STUDIO", os.path.dirname(HERE)), "models", "lbpcascade_animeface.xml")]

# ---------------------------------------------------------------- IO
def read_gray(path, start=None, dur=None, width=640):
    """Decode frames as gray uint8 at `width` px wide (keeps aspect). Returns array (n,h,w) and fps."""
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=width,height,r_frame_rate", "-of", "json", path], capture_output=True, text=True, check=True)
    s = json.loads(pr.stdout)["streams"][0]; n, d = s["r_frame_rate"].split("/"); fps = float(n) / float(d)
    W = width; H = int(round(s["height"] * W / s["width"] / 2) * 2)
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None: cmd += ["-ss", f"{start:.4f}"]
    cmd += ["-i", path]
    if dur is not None: cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-vf", f"scale={W}:{H}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W), fps

def read_audio(path, sr=16000, start=None, dur=None):
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None: cmd += ["-ss", f"{start:.4f}"]
    cmd += ["-i", path]
    if dur is not None: cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    return np.frombuffer(r.stdout, np.float32).copy() if r.returncode == 0 else np.zeros(0, np.float32)

def place(x, offset, n_samples, sr=16000):
    """Voice WAV placed `offset` s into a section of n_samples (as assemble_scene.py does)."""
    out = np.zeros(n_samples, np.float32); k = int(round(offset * sr))
    if k >= 0:
        seg = x[: max(0, n_samples - k)]; out[k:k + len(seg)] = seg
    else:
        seg = x[-k:-k + n_samples]; out[: len(seg)] = seg
    return out

# ---------------------------------------------------------------- signals
def speech_envelope(x, n_frames, fps, sr=16000):
    """Band-limited loudness per video frame (dB above the section's floor, 0..~40)."""
    hop = sr / fps; win = int(2 * hop); e = np.zeros(n_frames)
    if not len(x): return e
    xf = np.fft.rfftfreq(win, 1 / sr); band = (xf > 250) & (xf < 4000); w = np.hanning(win)
    for i in range(n_frames):
        c = int(i * hop + hop / 2); a = max(0, c - win // 2); seg = x[a:a + win]
        if len(seg) < win: seg = np.pad(seg, (0, win - len(seg)))
        e[i] = 10 * np.log10((np.abs(np.fft.rfft(seg * w))[band] ** 2).sum() + 1e-12)
    pk = np.percentile(e, 98)
    return np.clip(e - (pk - 40), 0, None)   # 40 dB range below the loud parts; silence/ambience -> 0

def faces(fr, cascade):
    """Mouth search windows from anime-face detections (every 4th frame).
    A face found in >= 30% of the sampled frames is 'steady': its mouth window is the lower middle of the
    median face box. Without a steady face (masks, profiles, tiny faces) the whole frame is searched."""
    if cascade is None: return []
    boxes = []; ns = 0
    for i in range(0, len(fr), 4):
        ns += 1
        for b in cascade.detectMultiScale(cv2.equalizeHist(fr[i]), 1.08, 3, minSize=(28, 28)):
            boxes.append(b)
    clusters = []
    for x, y, w, h in boxes:
        c = np.array([x + w / 2, y + h / 2])
        for cl in clusters:
            if np.linalg.norm(cl["c"] - c) < 0.5 * max(w, cl["w"]):
                cl["b"].append((x, y, w, h)); break
        else:
            clusters.append({"c": c, "w": w, "b": [(x, y, w, h)]})
    H, W = fr.shape[1:]; out = []
    for cl in sorted(clusters, key=lambda c: -len(c["b"])):
        if len(cl["b"]) < 0.3 * ns: continue
        x, y, w, h = np.median(np.array(cl["b"]), 0)
        out.append((int(max(0, x - 0.1 * w)), int(max(0, y + 0.35 * h)), int(min(W, x + 1.1 * w)), int(min(H, y + 1.3 * h))))
    return out[:2]

def stabilise(fr, region):
    """Remove camera motion in the region with phase correlation; returns aligned float crops."""
    x0, y0, x1, y1 = region; ref = fr[0, y0:y1, x0:x1].astype(np.float32); out = [ref]
    win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F); acc = np.zeros(2)
    for i in range(1, len(fr)):
        cur = fr[i, y0:y1, x0:x1].astype(np.float32)
        (dx, dy), _ = cv2.phaseCorrelate(fr[i - 1, y0:y1, x0:x1].astype(np.float32), cur, win)
        acc += (dx, dy)
        M = np.float32([[1, 0, -acc[0]], [0, 1, -acc[1]]])
        out.append(cv2.warpAffine(cur, M, (x1 - x0, y1 - y0), borderMode=cv2.BORDER_REPLICATE))
    return np.array(out)

def cell_motion(crops, cell):
    """Motion per frame for every cell (rows of a grid): mean |frame - previous|, region-wide part removed."""
    n, h, w = crops.shape; d = np.abs(np.diff(crops, axis=0)); d = np.concatenate([d[:1] * 0, d])
    cells = []; sig = []
    for y in range(0, h - cell + 1, max(4, cell // 2)):
        for x in range(0, w - cell + 1, max(4, cell // 2)):
            cells.append((x, y, cell, cell)); sig.append(d[:, y:y + cell, x:x + cell].mean((1, 2)))
    sig = np.array(sig); glob = np.median(sig, 0)
    return cells, np.clip(sig - glob, 0, None)

def smooth(v, s=1.5):
    k = np.exp(-0.5 * (np.arange(-4, 5) / s) ** 2); k /= k.sum()
    return np.convolve(v, k, "same")

def xcorr(a, m, maxlag):
    """Pearson r for lags -maxlag..maxlag; lag L>0 compares audio[t] with mouth[t+L] (audio leads)."""
    out = []
    for L in range(-maxlag, maxlag + 1):
        if L >= 0: x, y = a[: len(a) - L], m[L:]
        else: x, y = a[-L:], m[: len(m) + L]
        if len(x) < 12 or x.std() < 1e-6 or y.std() < 1e-6: out.append(0.0); continue
        out.append(float(np.corrcoef(x, y)[0, 1]))
    return np.array(out)

def mouth_signals(fr, cell):
    H, W = fr.shape[1:]
    crops = stabilise(fr, (0, 0, W, H)); cells, sig = cell_motion(crops, cell)
    return cells, np.array([smooth(np.log1p(v * 4), 1.5) for v in sig])

def locate(fr, fps, env, cascade=None, near_zero=None):
    """Pick the mouth cell. With near_zero=k (the clip's OWN generated audio, in sync by construction) the
    cell with the best correlation within +-k frames of zero lag wins. Otherwise (no reference) the cell with
    the best peak anywhere in the face window (steady anime face) or the whole frame wins (biased: lower trust)."""
    H, W = fr.shape[1:]; ea = smooth(env, 2.0); best = None
    win = faces(fr, cascade)
    for cell in (20, 32):
        cells, sig = mouth_signals(fr, cell)
        for k, (x, y, w, h) in enumerate(cells):
            if win and not any(r[0] <= x + w / 2 <= r[2] and r[1] <= y + h / 2 <= r[3] for r in win): continue
            L = near_zero if near_zero is not None else int(1.5 * fps)
            c = xcorr(ea, sig[k], L); j = int(np.argmax(c))
            if best is None or c[j] > best[0]: best = (float(c[j]), [x, y, w, h], j - L)
    return {"box": best[1], "r_locate": round(best[0], 3), "lag_locate": best[2], "face_windows": len(win)}

def signal_at(fr, box):
    H, W = fr.shape[1:]; x, y, w, h = box
    crops = stabilise(fr, (0, 0, W, H))
    d = np.abs(np.diff(crops, axis=0)); d = np.concatenate([d[:1] * 0, d])
    m = d[:, y:y + h, x:x + w].mean((1, 2)) - np.median(d.reshape(len(d), -1), 1)
    return smooth(np.log1p(np.clip(m, 0, None) * 4), 1.5)

def analyse(fr, fps, audio, sr=16000, maxlag_s=1.5, tol=0.125, min_r=0.3, cascade=None, debug=None,
            ref=None, box=None):
    """ref = (frames, audio) of the generator's original clip (same first frame), used to find the mouth."""
    n = len(fr); env = speech_envelope(audio, n, fps, sr)
    speech_s = float((env > 6).sum() / fps)
    res = {"frames": n, "speech_s": round(speech_s, 2)}
    act = np.where(env > 6)[0]
    if len(act): res["speech_range_s"] = [round(act[0] / fps, 3), round((act[-1] + 1) / fps, 3)]
    if speech_s < 0.4:
        res.update(verdict="n/a", why="no speech in the section audio"); return res
    if box is not None:
        res.update(mouth_box_640=list(box), located="given")
    elif ref is not None and len(ref[0]) > 24:
        renv = speech_envelope(ref[1], len(ref[0]), fps, sr)
        if (renv > 6).sum() / fps >= 0.6:
            lo = locate(ref[0], fps, renv, cascade, near_zero=2)
            res.update(mouth_box_640=lo["box"], located="reference clip (own audio, lag 0)", r_locate=lo["r_locate"])
    if "mouth_box_640" not in res:
        lo = locate(fr, fps, env, cascade)
        res.update(mouth_box_640=lo["box"], r_locate=lo["r_locate"],
                   located="auto, face window" if lo["face_windows"] else "auto, whole frame")
    maxlag = int(round(maxlag_s * fps)); ea = smooth(env, 2.0)
    c = xcorr(ea, signal_at(fr, res["mouth_box_640"]), maxlag); j = int(np.argmax(c)); rp = float(c[j])
    frac = 0.0
    if 0 < j < len(c) - 1:
        den = c[j - 1] - 2 * c[j] + c[j + 1]
        frac = 0.5 * (c[j - 1] - c[j + 1]) / den if abs(den) > 1e-9 else 0.0
    off = (j - maxlag + float(np.clip(frac, -0.5, 0.5))) / fps
    r0 = float(c[maxlag]); far = np.abs(np.arange(len(c)) - j) > int(0.4 * fps)
    r2 = float(c[far].max()) if far.any() else 0.0
    conf = float(np.clip(rp, 0, 1) * np.clip((rp - r2) / 0.15, 0, 1))
    res.update(offset_s=round(off, 3), offset_frames=round(off * fps, 1), r_peak=round(rp, 3), r_zero=round(r0, 3),
               r_second=round(r2, 3), confidence=round(conf, 3), edge=bool(j in (0, len(c) - 1)))
    if abs(off) <= tol and rp >= min_r:
        res["verdict"] = "approved"
    elif abs(off) > tol and rp >= min_r and rp - r0 >= 0.1 and conf >= 0.3 and not res["edge"]:
        res["verdict"] = "fail"
    elif abs(off) <= tol:
        res.update(verdict="review", why="weak mouth/speech correlation")
    else:
        res.update(verdict="review", why="offset found but not clearly better than zero lag")
    if res["located"].startswith("auto") and res["verdict"] == "fail" and conf < 0.5:
        res.update(verdict="review", why="mouth auto-located; offset needs a look")
    if res.get("located", "").startswith("reference") and res.get("r_locate", 1) < 0.5:
        res.update(verdict="review", why=f"mouth not reliably located (r {res['r_locate']:.2f} on the clip's own audio: speaker small, masked or off-centre); check by eye")
    if speech_s < 1.0 and res["verdict"] != "fail":
        res.update(verdict="review", why="line too short to measure (<1 s of speech)")
    if debug:
        f = cv2.cvtColor(fr[int(np.argmax(env))], cv2.COLOR_GRAY2BGR); x, y, w, h = res["mouth_box_640"]
        cv2.rectangle(f, (x, y), (x + w, y + h), (0, 0, 255), 2); cv2.imwrite(debug, f); res["debug_jpg"] = debug
    return res

def load_cascade(path=None):
    for p in [path] + CASCADE_CANDIDATES:
        if p and os.path.isfile(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty(): return c, p
    return None, None

def find_ref(clip, roots):
    """The un-warped generator clip: <clip stem>_plan.json -> "clip" (warp_lipsync.py writes it). None if the
    shot was not warped (then the shot's own audio, if any, is not used and the mouth is auto-located)."""
    pj = os.path.splitext(clip)[0] + "_plan.json"
    if not os.path.isfile(pj): return None
    c = json.load(open(pj)).get("clip")
    if not c: return None
    for r in [os.path.dirname(os.path.dirname(os.path.abspath(pj)))] + roots:
        q = c if os.path.isabs(c) else os.path.join(r, c)
        if os.path.isfile(q): return q
    return None

def load_ref(path, n):
    if not path: return None
    fr, fps = read_gray(path); x = read_audio(path)
    return (fr, x) if len(x) else None

# ---------------------------------------------------------------- CLI
def failures_of(rows, fps):
    """Machine-readable list of the sections that need a look: shot id, time range and frames in the checked
    video (the speech inside the section), reason, measured offset, suggested fix."""
    out = []
    for r in rows:
        if r["verdict"] not in ("fail", "review"): continue
        st = r.get("start_s", 0.0); sr = r.get("speech_range_s") or [0.0, r.get("end_s", st) - st]
        a, b = st + sr[0], st + sr[1]
        if r["verdict"] == "fail" and "offset_s" in r and not r.get("why"):
            o = r["offset_s"]; reason = (f"audio is {abs(o):.2f}s ({abs(round(o * fps))} frames) "
                                         f"{'before' if o > 0 else 'after'} the mouth")
        else:
            reason = r.get("why", "")
        f = {"id": r["id"], "verdict": r["verdict"], "reason": reason, "start_s": round(a, 3), "end_s": round(b, 3),
             "start_frame": int(round(a * fps)), "end_frame": int(round(b * fps)),
             "section_start_s": r.get("start_s"), "section_end_s": r.get("end_s")}
        for k in ("offset_s", "offset_frames", "r_peak", "r_zero", "confidence", "suggested_offset", "mix_vs_stem_s", "debug_jpg"):
            if k in r: f[k] = r[k]
        out.append(f)
    return out

def report(rows, out, title, meta, fps=24.0):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cnt = {}
    for r in rows: cnt[r["verdict"]] = cnt.get(r["verdict"], 0) + 1
    fl = failures_of(rows, fps)
    overall = "fail" if cnt.get("fail") else "review" if cnt.get("review") else "pass"
    summ = {"overall": overall, "pass": overall == "pass", "counts": cnt, "failures": fl}
    json.dump({"title": title, **meta, **summ, "sections": rows}, open(out + ".json", "w"), indent=1)
    json.dump({"title": title, **summ}, open(out + ".failures.json", "w"), indent=1)
    L = [f"# Sync check: {title}", "", f"**Overall: {overall.upper()}**. Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())), "",
         "| section | time | verdict | offset (s, + = audio first) | r peak / zero | note |", "|---|---|---|---|---|---|"]
    for r in rows:
        tm = f"{r.get('start_s', 0):.2f}-{r.get('end_s', 0):.2f}" if "start_s" in r else ""
        off = f"{r['offset_s']:+.2f}" if "offset_s" in r else ""
        rr = f"{r['r_peak']:.2f} / {r['r_zero']:.2f}" if "r_peak" in r else ""
        note = r.get("why", "") + (f" try voice offset {r['suggested_offset']}" if "suggested_offset" in r else "")
        L.append(f"| {r['id']} | {tm} | {r['verdict']} | {off} | {rr} | {note.strip()} |")
    if fl:
        L += ["", "Needs a look:"] + [f"- {f['id']} {f['start_s']:.2f}-{f['end_s']:.2f}s (frames {f['start_frame']}-{f['end_frame']}): {f['verdict']}, {f['reason']}"
                                      + (f"; try voice offset {f['suggested_offset']}" if "suggested_offset" in f else "") for f in fl]
    open(out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"SYNC_CHECK {overall.upper()}: " + (", ".join(f"{f['id']}@{f['start_s']:.2f}-{f['end_s']:.2f}s" for f in fl) or "no failing sections") + f"  -> {out}.failures.json")
    return cnt

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("clip"); c.add_argument("video"); c.add_argument("--audio"); c.add_argument("--offset", type=float, default=0.0)
    c.add_argument("--shift", type=float, default=0.0, help="test only: delay the audio by this many seconds")
    c.add_argument("--ref", help="the generator's original clip (own audio) to find the mouth; default: from <clip>_plan.json")
    c.add_argument("--out")
    s = sub.add_parser("scene"); s.add_argument("--config", required=True); s.add_argument("--video", help="finished cut to check (else each shot src + its voice)")
    s.add_argument("--only", help="comma list of shot ids"); s.add_argument("--vo", default="", help="comma list of voice-over shot ids (n/a)")
    s.add_argument("--out", required=True)
    s.add_argument("--audio", choices=["stem", "mix"], default="stem", help="with --video: dialogue stem rebuilt from scene.json (default) or the cut's own mix")
    for p in (c, s):
        p.add_argument("--tol", type=float, default=0.125); p.add_argument("--min-r", type=float, default=0.3)
        p.add_argument("--max-lag", type=float, default=1.5); p.add_argument("--cascade"); p.add_argument("--debug-dir")
    a = ap.parse_args(); casc, cpath = load_cascade(a.cascade)
    if casc is None: print("note: anime face cascade not found; searching the whole frame (slower, less sure)", file=sys.stderr)
    kw = dict(tol=a.tol, min_r=a.min_r, maxlag_s=a.max_lag, cascade=casc)
    if a.debug_dir: os.makedirs(a.debug_dir, exist_ok=True)
    rows = []
    if a.mode == "clip":
        fr, fps = read_gray(a.video); n = len(fr); sr = 16000; ns = int(n / fps * sr)
        x = read_audio(a.audio) if a.audio else read_audio(a.video)
        x = place(x, (a.offset if a.audio else 0.0) + a.shift, ns)
        ref = load_ref(a.ref or find_ref(a.video, [os.getcwd()]), n)
        r = analyse(fr, fps, x, debug=os.path.join(a.debug_dir, "clip.jpg") if a.debug_dir else None, ref=ref, **kw)
        r["id"] = os.path.basename(a.video); rows.append(r)
        if a.out: report(rows, a.out, a.video, {"cascade": cpath}, fps)
        else: print(json.dumps(r, indent=1))
        return 1 if r["verdict"] == "fail" else 2 if r["verdict"] == "review" else 0
    cfg = json.load(open(a.config)); root = os.path.dirname(os.path.abspath(a.config)); fps = float(cfg.get("fps", 24))
    rp = lambda p: p if os.path.isabs(p) else os.path.join(root, p)
    only = set(filter(None, (a.only or "").split(","))); vo = set(filter(None, a.vo.split(",")))
    t = 0
    for sh in cfg["shots"]:
        n = int(sh["frames"]); st, en = t / fps, (t + n) / fps; t += n
        if only and sh["id"] not in only: continue
        row = {"id": sh["id"], "start_s": round(st, 3), "end_s": round(en, 3), "src": sh["src"]}
        if not sh.get("voice"):
            continue
        if sh.get("vo") or sh.get("sync_check") is False or sh["id"] in vo:
            row.update(verdict="n/a", why="voice-over / speaker off screen"); rows.append(row); continue
        dbg = os.path.join(a.debug_dir, sh["id"] + ".jpg") if a.debug_dir else None
        try:
            if a.video:
                fr, vf = read_gray(a.video, st, n / fps); fr = fr[:n]; ns = int(n / fps * 16000)
                stem = place(read_audio(rp(sh["voice"]["wav"])), float(sh["voice"].get("offset", 0)), ns)
                mix = read_audio(a.video, start=st, dur=n / fps)
                if a.audio == "mix":
                    x = mix; row["audio"] = "final mix"
                else:
                    # SFX/music in the mix fool the envelope: use the dialogue stem (the voice WAV at its
                    # scene.json offset) and separately confirm the mix carries that stem at the same time.
                    x = stem; row["audio"] = "dialogue stem (scene.json)"
                    em, es = speech_envelope(mix, n, vf), speech_envelope(stem, n, vf)
                    cm = xcorr(smooth(es, 2.0), smooth(em, 2.0), int(0.5 * vf)); jm = int(np.argmax(cm))
                    row["mix_vs_stem_s"] = round((jm - int(0.5 * vf)) / vf, 3); row["mix_vs_stem_r"] = round(float(cm[jm]), 3)
            else:
                i0 = int(sh.get("in", 0)); fr, vf = read_gray(rp(sh["src"])); fr = fr[i0:i0 + n]
                x = place(read_audio(rp(sh["voice"]["wav"])), float(sh["voice"].get("offset", 0)), int(n / fps * 16000))
                row["audio"] = sh["voice"]["wav"]
            rf = sh.get("sync_ref") and rp(sh["sync_ref"]) or find_ref(rp(sh["src"]), [root, os.getcwd()])
            if rf: row["ref"] = os.path.relpath(rf, root)
            row.update(analyse(fr, vf, x, debug=dbg, ref=load_ref(rf, n), **kw))
            if row.get("offset_s") is not None and row["verdict"] in ("fail", "review") and 0.04 < abs(row["offset_s"]) <= 0.3:
                # small residual: moving the voice is enough (bigger ones: re-warp with per-phrase snapped spans)
                row["suggested_offset"] = round(float(sh["voice"].get("offset", 0)) + row["offset_s"], 2)
            if abs(row.get("mix_vs_stem_s", 0)) > a.tol and row.get("mix_vs_stem_r", 0) > 0.5:
                row.update(verdict="fail", why=f"voice in the mix is {row['mix_vs_stem_s']:+.2f}s off its scene.json slot")
        except Exception as e:
            row.update(verdict="review", why=f"error: {e}")
        rows.append(row); print(sh["id"], row["verdict"], row.get("offset_s"), row.get("r_peak"), flush=True)
        pass
    cnt = report(rows, a.out, a.video or a.config, {"cascade": cpath, "tol_s": a.tol, "min_r": a.min_r}, fps)
    return 1 if cnt.get("fail") else 2 if cnt.get("review") else 0

if __name__ == "__main__":
    sys.exit(main())
