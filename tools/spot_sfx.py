#!/usr/bin/env python3
"""Propose SFX cues from the picture (motion onsets, impacts, flashes), anchored to shot + frame; score proposals.

    spot_sfx.py propose --scene scene.json --video renders/cut.mp4 --out sfx/proposed.json [--sheets sfx/spots]
    spot_sfx.py compare --proposed sfx/proposed.json --cues sfx/cues.json --scene scene.json [--tol 2]
    spot_sfx.py events  --video clip.mp4 [--start 0 --end 120]          # raw motion events of one video (JSON)

Motion per frame: mean absolute difference of a 192x108 gray copy after removing the camera shift (phase correlation),
so pans do not count. Per shot (cut frames are skipped):
  onset   motion rises above max(1.2, 2.2 x the shot's median) from a calmer stretch -> "foley" cue, sync "onset"
          (something starts moving: a draw, a whip, a throw; whooshes start here)
  impact  motion falls to under 45% within 2 frames after a fast stretch -> "hard" cue, sync "peak" on the last
          moving frame (contact: lands, hits, closes)
  flash   mean luma jumps by >= 6 levels in one frame -> "design" cue (glint, spark, magic)
Events closer than 4 frames are merged (strongest kept); at most --max-per-shot per shot.
Each proposal: {"id", "shot", "frame" (0-based inside the shot as it plays in the cut), "t" (cut seconds + cue sheet
"start"), "kind", "layer", "sync", "score", "event", "prompt": ""}. The prompt is left empty on purpose: naming the
sound is the one judgement step. With --sheets, one 6-frame strip per proposal (frame-2..frame+3) is written so the
cue can be named from that strip alone. Proposals can be pasted into the cue sheet as they are (make_sfx.py resolves
"shot" + "frame" through --scene, so re-timing a shot moves its cues).
compare: precision / recall of proposals against a hand cue sheet within +-tol frames (also at +-6). Exit 0.
Deterministic. Exit 1 on unreadable input.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import cv2

W, H = 192, 108

def gray_frames(video):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video, "-map", "0:v:0", "-vf", f"scale={W}:{H}:flags=area,format=gray",
                          "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    out = []
    while True:
        b = p.stdout.read(W * H)
        if len(b) < W * H: break
        out.append(np.frombuffer(b, np.uint8).astype(np.float32))
    p.wait(); return np.array(out).reshape(-1, H, W) if out else np.zeros((0, H, W), np.float32)

def motion(fr, grid=(4, 3)):
    """Per-frame motion = the busiest grid cell's mean change after removing the camera shift (small props count),
    with held frames (generator/warp repeats: a near-zero frame between two moving ones) filled from their neighbours."""
    n = len(fr); m = np.zeros(n); L = fr.reshape(n, -1).mean(1) if n else np.zeros(0)
    win = cv2.createHanningWindow((W, H), cv2.CV_32F); gx, gy = grid; b = 6
    for t in range(1, n):
        (dx, dy), _ = cv2.phaseCorrelate(fr[t - 1], fr[t], win)
        prev = cv2.warpAffine(fr[t - 1], np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        d = np.abs(fr[t] - prev)[b:-b, b:-b]; hh, ww = d.shape
        m[t] = max(float(d[j * hh // gy:(j + 1) * hh // gy, i * ww // gx:(i + 1) * ww // gx].mean()) for i in range(gx) for j in range(gy))
    raw = m.copy()
    for t in range(1, n - 1):          # runs of 1-2 held frames between moving ones
        for k in (1, 2):
            if t + k < n and raw[t:t + k].max() < 0.35 * min(raw[t - 1], raw[t + k]):
                m[t:t + k] = 0.5 * (raw[t - 1] + raw[t + k]); break
    return m, L

def events(m, L, f0, f1, max_n=6):
    """Events inside [f0, f1) of the motion curve; frame numbers relative to f0 (the first frame after the cut is 1)."""
    from scipy.signal import find_peaks
    seg = m[f0 + 1:f1]; ev = []
    if len(seg) < 6: return []
    med = float(np.median(seg)); off = f0 + 1
    pk, pp = find_peaks(seg, prominence=max(1.5, 0.3 * med))
    for i, pr in zip(pk, pp["prominences"]):
        ev.append({"frame": int(i + off - f0), "kind": "peak", "score": round(float(pr / max(med, 0.5)), 2)})
        j = i + 1                           # impact: the motion collapses right after the peak
        while j + 1 < len(seg) and seg[j + 1] < seg[j]: j += 1
        drop = seg[i] - seg[min(i + 2, len(seg) - 1)]
        if drop >= 0.35 * seg[i] and drop >= 1.5:
            ev.append({"frame": int(i + 1 + off - f0), "kind": "impact", "score": round(float(drop / max(med, 0.5)), 2)})
    vl, vp = find_peaks(-seg, prominence=max(1.0, 0.25 * med))
    for i, pr in zip(vl, vp["prominences"]):
        if seg[i:i + 8].max() >= 1.5 * seg[i] + 1.0:
            ev.append({"frame": int(i + off - f0), "kind": "onset", "score": round(float(pr / max(med, 0.5)), 2)})
    if seg[:3].mean() >= max(4.0, 1.2 * med):   # the action is already running when the shot starts: a sound on the cut
        ev.append({"frame": 1, "kind": "cut", "score": round(float(seg[:3].mean() / max(med, 0.5)), 2)})
    for t in range(f0 + 2, f1):
        if L[t] - L[t - 1] >= 6.0: ev.append({"frame": t - f0, "kind": "flash", "score": round(float(L[t] - L[t - 1]), 2)})
    ev.sort(key=lambda e: (-e["score"], e["frame"])); kept = []
    for e in ev:
        if all(abs(e["frame"] - k["frame"]) >= 4 for k in kept): kept.append(e)
    return sorted(kept[:max_n], key=lambda e: e["frame"])

def shot_rows(cfg):
    t = 0; rows = []
    for s in cfg["shots"]:
        rows.append({"id": s["id"], "f0": t, "f1": t + int(s["frames"])}); t += int(s["frames"])
    return rows

LAYER = {"onset": ("foley", "onset"), "peak": ("foley", "peak"), "impact": ("hard", "peak"), "flash": ("design", "onset"), "cut": ("design", "onset")}

def cue_frame(c, rows, fps, start):
    """Cut frame of a cue: shot + frame when anchored, else round((t - start) * fps)."""
    if c.get("shot") is not None and c.get("frame") is not None:
        for r in rows:
            if r["id"] == c["shot"]: return r["f0"] + int(c["frame"])
        return None
    return int(round((float(c["t"]) - start) * fps))

def cmd_propose(a):
    cfg = json.load(open(a.scene)); fps = int(cfg.get("fps", 24)); rows = shot_rows(cfg)
    fr = gray_frames(a.video)
    if not len(fr): sys.exit("no frames in " + a.video)
    m, L = motion(fr); props = []
    for r in rows:
        for e in events(m, L, r["f0"], min(r["f1"], len(m)), a.max_per_shot):
            lay, sy = LAYER[e["kind"]]; f = r["f0"] + e["frame"]
            props.append({"id": f"{r['id']}_f{e['frame']:03d}_{e['kind']}", "shot": r["id"], "frame": e["frame"], "t": round(a.start + f / fps, 3),
                          "kind": e["kind"], "layer": lay, "sync": sy, "score": e["score"], "event": f"{e['kind']} in {r['id']} at frame {e['frame']}",
                          "prompt": "", "dur": 0.6 if e["kind"] != "flash" else 0.5})
    out = {"start": a.start, "duration": round(len(fr) / fps, 3), "source": a.video, "motion_per_frame": [round(float(x), 2) for x in m], "cues": props}
    json.dump(out, open(a.out, "w"), indent=1)
    if a.sheets:
        os.makedirs(a.sheets, exist_ok=True); cap = cv2.VideoCapture(a.video)
        for p in props:
            f = next(r["f0"] for r in rows if r["id"] == p["shot"]) + p["frame"]; tiles = []
            for k in range(f - 2, f + 4):
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, k)); ok, im = cap.read()
                im = cv2.resize(im if ok else np.zeros((H, W, 3), np.uint8), (256, 144))
                cv2.putText(im, f"{k - f:+d}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255) if k != f else (0, 255, 255), 2)
                tiles.append(im)
            cv2.imwrite(os.path.join(a.sheets, p["id"] + ".jpg"), np.hstack(tiles))
    print(f"SPOT_SFX: {len(props)} proposal(s) -> {a.out}" + (f" (strips in {a.sheets})" if a.sheets else "")); return 0

def match(pf, hf, tol):
    used = set(); tp = 0
    for h in hf:
        best = min(((abs(p - h), i) for i, p in enumerate(pf) if i not in used and abs(p - h) <= tol), default=None)
        if best: used.add(best[1]); tp += 1
    return tp

def cmd_compare(a):
    cfg = json.load(open(a.scene)); fps = int(cfg.get("fps", 24)); rows = shot_rows(cfg)
    P = json.load(open(a.proposed)); C = json.load(open(a.cues))
    pf = [cue_frame(c, rows, fps, float(P.get("start", 0))) for c in P["cues"]]; hf = [cue_frame(c, rows, fps, float(C.get("start", 0))) for c in C["cues"]]
    pf = [x for x in pf if x is not None]; hf = [x for x in hf if x is not None]; rep = {"proposals": len(pf), "hand_cues": len(hf)}
    for tol in sorted({a.tol, 6}):
        tp = match(pf, hf, tol)
        rep[f"tol_{tol}"] = {"matched": tp, "precision": round(tp / max(len(pf), 1), 2), "recall": round(tp / max(len(hf), 1), 2)}
    rep["per_cue"] = []
    for c, h in zip(C["cues"], hf):
        near = min(pf, key=lambda p: abs(p - h)) if pf else None
        rep["per_cue"].append({"id": c.get("id"), "cut_frame": h, "nearest_proposal_frame": near, "off_frames": None if near is None else near - h})
    print(json.dumps(rep, indent=1))
    if a.out: json.dump(rep, open(a.out, "w"), indent=1)
    return 0

def cmd_events(a):
    fr = gray_frames(a.video); m, L = motion(fr); e = events(m, L, a.start, a.end or len(m), 99)
    print(json.dumps({"frames": len(m), "events": e})); return 0

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("propose"); p.add_argument("--scene", required=True); p.add_argument("--video", required=True); p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0.0, help="cue sheet start (seconds added to cut times)"); p.add_argument("--sheets"); p.add_argument("--max-per-shot", type=int, default=6)
    c = sub.add_parser("compare"); c.add_argument("--proposed", required=True); c.add_argument("--cues", required=True); c.add_argument("--scene", required=True)
    c.add_argument("--tol", type=int, default=2); c.add_argument("--out")
    e = sub.add_parser("events"); e.add_argument("--video", required=True); e.add_argument("--start", type=int, default=0); e.add_argument("--end", type=int)
    a = ap.parse_args()
    return {"propose": cmd_propose, "compare": cmd_compare, "events": cmd_events}[a.cmd](a)

if __name__ == "__main__":
    sys.exit(main())
