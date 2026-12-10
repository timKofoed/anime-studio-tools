#!/usr/bin/env python3
"""Automatic check that a moving object follows its planned path (no judgement needed).

Finds the object's pixels in every frame, tracks their centroid and compares it with the
path JSON (objpath.py). Three ways to find the pixels:
  --layer DIR           RGBA frames (frame_0000.png ...) from key_object.py or composite_object.py --layer-out
  --video V             a clip on flat chroma (keyed on the fly)
  --video V --reference R   frame difference between the composite and the same clip without the object

Timed mode (default): frame k of the clip is shot frame --offset+k, compared with the expected
position of the visible part of the object at that frame. --untimed (for generated clips whose
timing is free): each centroid is projected onto the path; checks distance, forward progress and
that it gets to the end. Exit 0 = PASS. Writes a JSON report:
  {"result", "checks": {name: {"ok", ...}}, "failing": [{"frame", "check", "reason"}], "look_at": [...], "frames": [...]}
look_at = first, middle and last frame of the move plus every failing frame: the only frames to inspect.

    python check_path_motion.py path.json --layer comp/layer --offset 0 --out check.json
    python check_path_motion.py path.json --video gen_green.mp4 --untimed --out check_gen.json
    python check_path_motion.py path.json --video final.mp4 --reference base_clean.mp4 --out check_final.json
"""
import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objpath  # noqa: E402
from key_object import key_color, key_frame  # noqa: E402


def frames_from(a, size):
    if a.layer:
        for p in sorted(glob.glob(os.path.join(a.layer, "frame_*.png"))):
            im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if (im.shape[1], im.shape[0]) != size:
                im = cv2.resize(im, size)
            alpha = im[..., 3].astype(np.float32) / 255 if im.shape[2] == 4 else np.zeros(im.shape[:2], np.float32)
            yield alpha, im[..., :3]
        return
    cap = cv2.VideoCapture(a.video)
    ref = cv2.VideoCapture(a.reference) if a.reference else None
    key = None
    while True:
        ok, f = cap.read()
        if not ok:
            return
        f = cv2.resize(f, size) if (f.shape[1], f.shape[0]) != size else f
        if ref is not None:
            ok2, r = ref.read()
            if not ok2:
                return
            r = cv2.resize(r, size) if (r.shape[1], r.shape[0]) != size else r
            d = cv2.absdiff(f, r).max(axis=2)
            yield (d > a.diff_thr).astype(np.float32), f
        else:
            key = key if key is not None else key_color(f)
            kf = key_frame(f, key)
            yield kf[..., 3].astype(np.float32) / 255, kf[..., :3]


def centroid(alpha, min_area):
    m = (alpha > 0.3).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
    area = int(keep.sum())
    if area == 0:
        return None, 0
    ys, xs = np.nonzero(keep)
    return (float(xs.mean()), float(ys.mean())), area


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--layer")
    ap.add_argument("--video")
    ap.add_argument("--reference")
    ap.add_argument("--offset", type=int, default=0, help="shot frame number of the clip's first frame")
    ap.add_argument("--untimed", action="store_true")
    ap.add_argument("--tol", type=float, help="max centroid error in px (default: spec tolerance_px or 30)")
    ap.add_argument("--min-area", type=int, default=30, help="ignore specks smaller than this (px)")
    ap.add_argument("--diff-thr", type=float, default=28)
    ap.add_argument("--min-step", type=float, default=4.0, help="px/frame below which the object counts as hanging")
    ap.add_argument("--max-stall", type=int, default=2, help="allowed consecutive hanging frames before the end")
    ap.add_argument("--area-min", type=float, default=0.5, help="min object area / sprite area (motion blur lowers it)")
    ap.add_argument("--area-max", type=float, default=1.6, help="max object area / sprite area (blur/streak raise it)")
    ap.add_argument("--max-foreign", type=float, default=0.08, help="max share of object pixels in colours the sprite lacks")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (a.layer or a.video):
        ap.error("give --layer or --video")

    spec = objpath.load_spec(a.spec)
    base = os.path.dirname(os.path.abspath(a.spec))
    w, h = spec["canvas"]
    tol = a.tol or float(spec.get("tolerance_px", 30))
    path, pl = objpath.plan(spec)
    exp = {p["frame"]: p for p in pl}
    sprite, anchor = objpath.load_sprite(spec, base)
    end_xy = objpath.end_mark(spec, path)
    end_s = path.project(end_xy)[0]
    # The path describes the sprite's anchor; the detected centroid is the pixel centroid.
    sa = sprite[..., 3]
    ys, xs = np.nonzero(sa > 0.3)
    off = np.array([xs.mean() - anchor[0], ys.mean() - anchor[1]]) if len(xs) else np.zeros(2)
    ang_off = float(spec["object"].get("angle_offset_deg", 0))

    def to_anchor(c):
        if spec["object"].get("orient", "tangent") != "tangent":
            return c
        s0, _ = path.project(c)
        t = np.radians(path.at(s0)[1] + ang_off)
        r = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        return tuple(np.array(c) - r @ off)

    # where the planned object should appear: the same render as composite_object.py (motion blur, streak)
    from composite_object import procedural_layers
    expected = {} if a.untimed else procedural_layers(spec, sprite, anchor, w, h)
    rows = []
    # colour palette of the sprite (16 levels per channel, widened by one level)
    sp = np.clip(sprite[..., :3] / np.maximum(sprite[..., 3:4], 1e-3) * 255, 0, 255).astype(np.uint8)[sa > 0.5] // 16
    pal = np.zeros((16, 16, 16), bool)
    for db in (-1, 0, 1):
        for dg in (-1, 0, 1):
            for dr in (-1, 0, 1):
                q = np.clip(sp + [db, dg, dr], 0, 15)
                pal[q[:, 0], q[:, 1], q[:, 2]] = True
    if spec.get("streak"):  # the streak's own colour is part of the planned object
        r_, g_, b_ = spec["streak"].get("color", [235, 235, 235])
        sc = np.array([b_, g_, r_], float) / 16
        uniq = np.unique(sp, axis=0).astype(float)
        for v in np.linspace(0, 1, 9):  # streak over the object, and the streak fading out
            for q in np.vstack([uniq * (1 - v) + sc * v, sc[None] * v]).astype(int):
                q = np.clip(q, 0, 15)
                pal[max(q[0] - 1, 0):q[0] + 2, max(q[1] - 1, 0):q[1] + 2, max(q[2] - 1, 0):q[2] + 2] = True
    for k, (alpha, bgr) in enumerate(frames_from(a, (w, h))):
        fr = a.offset + k
        c, area = centroid(alpha, a.min_area)
        row = dict(frame=fr, visible=c is not None, area=area)
        if c:
            px = bgr[alpha > 0.6] // 16
            row["foreign_colour"] = round(float((~pal[px[:, 0], px[:, 1], px[:, 2]]).mean()), 3) if len(px) else 0.0
        if c:
            row["x"], row["y"] = round(c[0], 1), round(c[1], 1)
            s, dist = path.project(to_anchor(c))
            row["s"], row["dist_to_path"] = round(s, 4), round(dist, 1)
        if not a.untimed and fr in exp:
            ec, earea = centroid(expected[fr][..., 3], a.min_area)
            row["exp_area"] = earea
            row["expected_visible"] = ec is not None
            if ec:
                row["ex"], row["ey"] = round(ec[0], 1), round(ec[1], 1)
            if ec and c:
                row["err"] = round(float(np.hypot(c[0] - ec[0], c[1] - ec[1])), 1)
        rows.append(row)

    checks = {}
    vis = [r for r in rows if r["visible"]]
    if a.untimed:
        moving = vis
    else:
        moving = [r for r in rows if r["frame"] in exp]
        stray = [r["frame"] for r in rows if r["frame"] not in exp and r["visible"]]
        checks["nothing_outside_the_move"] = dict(ok=not stray, frames=stray)
        errs = [r.get("err") for r in moving if r.get("expected_visible")]
        missing = [r["frame"] for r in moving if r.get("expected_visible") and not r["visible"]]
        ea = [r["exp_area"] for r in moving if r.get("exp_area")]
        speck = 0.1 * float(np.median(ea)) if ea else a.min_area
        extra = [r["frame"] for r in moving if not r.get("expected_visible") and r["visible"] and r["area"] > speck]
        good = [e for e in errs if e is not None]
        checks["on_path_in_time"] = dict(ok=bool(good) and max(good) <= tol and not missing and not extra,
                                         max_err=max(good) if good else None,
                                         mean_err=round(float(np.mean(good)), 1) if good else None,
                                         tol=tol, missing_frames=missing, unexpected_frames=extra)
    mv = [r for r in moving if r["visible"]]
    dists = [r["dist_to_path"] for r in mv]
    checks["near_path"] = dict(ok=bool(dists) and max(dists) <= tol, max_dist=max(dists) if dists else None, tol=tol)
    ss = [r["s"] for r in mv]
    back = [mv[i + 1]["frame"] for i in range(len(ss) - 1) if ss[i + 1] < ss[i] - 0.01]
    checks["forward_only"] = dict(ok=len(ss) >= 2 and not back and ss[-1] > ss[0], backward_frames=back,
                                  s_first=ss[0] if ss else None, s_last=ss[-1] if ss else None)
    last = mv[-1] if mv else None
    exits = last is not None and (end_xy[0] < 0 or end_xy[0] >= w or end_xy[1] < 0 or end_xy[1] >= h)
    if last:
        reached = (np.hypot(last["x"] - end_xy[0], last["y"] - end_xy[1]) <= 2 * tol or last["s"] >= end_s - 0.1
                   or (exits and (last["x"] < 40 or last["x"] > w - 40 or last["y"] < 40 or last["y"] > h - 40
                                  or last["s"] >= 0.6)))
        gone_after = all(not r["visible"] for r in rows if r["frame"] > last["frame"] and r in moving)
    else:
        reached, gone_after = False, False
    checks["reaches_end"] = dict(ok=bool(reached), end_mark=end_xy, end_offscreen=exits,
                                 last_seen=[last["x"], last["y"]] if last else None,
                                 gone_after_last_seen=gone_after)
    run, worst, stall_frames = 0, 0, []
    for i in range(1, len(mv)):
        step = np.hypot(mv[i]["x"] - mv[i - 1]["x"], mv[i]["y"] - mv[i - 1]["y"])
        run = run + 1 if step < a.min_step and mv[i]["s"] < end_s - 0.05 else 0
        worst = max(worst, run)
        if run > a.max_stall:
            stall_frames.append(mv[i]["frame"])
    full = float((sa > 0.3).sum())
    margin = 0.05 * max(w, h)
    inner = [r for r in mv if margin < r["x"] < w - margin and margin < r["y"] < h - margin
             and (a.untimed or r.get("expected_visible"))]
    # untimed: area vs the sprite; timed: area vs the planned render of that frame (blur and streak included)
    ratios = [round(r["area"] / max(full if a.untimed else r.get("exp_area", full), 1), 2) for r in inner]
    lo = a.area_min if not a.reference else min(a.area_min, 0.25)  # differencing misses low-contrast object pixels
    bad = [r["frame"] for r, q in zip(inner, ratios) if not (lo <= q <= a.area_max)]
    checks["size_stable"] = dict(ok=not bad, frames=bad, area_ratio_range=[min(ratios), max(ratios)] if ratios else None,
                                 allowed=[lo, a.area_max],
                                 note="object area vs the sprite; catches leaked guide lines, extra objects, shrinking")
    fc = [(r["frame"], r["foreign_colour"]) for r in mv if r.get("foreign_colour", 0) > a.max_foreign]
    checks["colours_match_sprite"] = dict(ok=not fc, frames=fc, max_foreign=a.max_foreign,
                                          note="share of object pixels with colours not in the sprite (leaked marks, other objects)")
    checks["no_hanging"] = dict(ok=worst <= a.max_stall, longest_stall_frames=worst, min_step=a.min_step)
    ok = all(c["ok"] for c in checks.values())
    failing = []
    for r in mv:
        if r.get("err") is not None and r["err"] > tol:
            failing.append(dict(frame=r["frame"], check="on_path_in_time", reason=f"{r['err']} px from the planned position"))
        if r["dist_to_path"] > tol:
            failing.append(dict(frame=r["frame"], check="near_path", reason=f"{r['dist_to_path']} px off the path"))
    if not a.untimed:
        c = checks["on_path_in_time"]
        failing += [dict(frame=f, check="on_path_in_time", reason="object missing") for f in c["missing_frames"]]
        failing += [dict(frame=f, check="on_path_in_time", reason="object visible where the plan has none")
                    for f in c["unexpected_frames"]]
        failing += [dict(frame=f, check="nothing_outside_the_move", reason="object pixels outside the move")
                    for f in checks["nothing_outside_the_move"]["frames"]]
    failing += [dict(frame=f, check="forward_only", reason="moved backwards along the path") for f in back]
    failing += [dict(frame=f, check="size_stable", reason="object area jumps (leaked marks, extra or shrinking object)")
                for f in bad]
    failing += [dict(frame=f, check="colours_match_sprite", reason=f"{q:.0%} of object pixels in colours the sprite lacks")
                for f, q in fc]
    failing += [dict(frame=f, check="no_hanging", reason="object hangs (moves less than min-step)") for f in stall_frames]
    if not checks["reaches_end"]["ok"]:
        failing.append(dict(frame=last["frame"] if last else a.offset, check="reaches_end",
                            reason="last seen far from the end mark"))
    if not checks["forward_only"]["ok"] and not back:
        failing.append(dict(frame=mv[0]["frame"] if mv else a.offset, check="forward_only", reason="no forward progress"))
    span = [r["frame"] for r in moving] or [a.offset]
    look = sorted({span[0], span[len(span) // 2], span[-1]} | {f["frame"] for f in failing})
    rep = dict(result="PASS" if ok else "FAIL", mode="untimed" if a.untimed else "timed",
               source=a.layer or a.video, reference=a.reference, checks=checks,
               failing=sorted(failing, key=lambda f: f["frame"]), look_at=look, frames=rows)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(rep["result"], "-", ", ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in checks.items()),
          f"| look at frames {look}")
    for f in rep["failing"][:40]:
        print(f"  frame {f['frame']}: {f['check']}: {f['reason']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
