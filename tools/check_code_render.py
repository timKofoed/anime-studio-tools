#!/usr/bin/env python3
"""check_code_render.py - QA gate for code-rendered shots. Lists only the failing frames.

Checks
  frames     every frame 0..num_frames-1 exists as f%04d.png, size matches cues, and
             --video (optional MP4) has the same frame count, size and duration
  timing     each cue event peaks on its exact peak_frame (and restrike frame), measured
             on mean luma of the checked frames (optionally inside --region)
  relight    with --background (the same shot before the character composite) the
             character area must brighten on each peak frame (--char-region or the
             changed area between --background and the composite)
  exposure   no black frames (mean luma < --black) and no blown frames (mean luma >
             --bright-mean, or more than --blown-frac of pixels >= 252)
  flicker    frame-to-frame change outside event windows stays smooth: a frame is
             flagged when its change exceeds --flicker-ratio x the local median and
             the local median + --flicker-abs

Exit 0 = PASS, 1 = FAIL (failing frames printed per check). Use lossless PNG frames;
for edge leaks run check_matte_leak.py on the composite vs the background frames.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

DEFAULT_ENVELOPE = {
    "pre_level": 0.22, "hold_level": 0.86, "decay": 0.32,
    "restrike_level": 0.82, "restrike_decay": 0.36, "restrike_frames": 10,
}


def idx_of(p: str) -> int:
    m = re.findall(r"\d+", os.path.basename(p))
    return int(m[-1]) if m else -1


def load_dir(d: str) -> dict[int, str]:
    return {idx_of(p): p for p in glob.glob(os.path.join(d, "*.png"))}


def luma(path: str) -> np.ndarray:
    im = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    return 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]


def parse_region(s: str | None, w: int, h: int):
    if not s:
        return None
    x1, y1, x2, y2 = [int(round(float(v))) for v in s.split(",")]
    return max(0, x1), max(0, y1), min(w, x2), min(h, y2)


def events_of(cues: dict) -> list[dict]:
    return cues.get("events", cues.get("strikes", []))


def envelope(e: dict, env: dict, f: int) -> float:
    peak = int(e["peak_frame"])
    df = f - peak
    dur = int(e.get("duration_frames", 14))
    val = 0.0
    if -1 <= df <= dur:
        if df == -1:
            val = env["pre_level"]
        elif df == 0:
            val = 1.0
        elif df == 1:
            val = env["hold_level"]
        else:
            val = math.exp(-env["decay"] * (df - 1))
    rs = e.get("restrike_offset_frames")
    if rs:
        dr = f - (peak + int(rs))
        if 0 <= dr <= int(env["restrike_frames"]):
            re = env["restrike_level"] if dr == 0 else math.exp(-env["restrike_decay"] * dr) * (env["restrike_level"] - 0.06)
            val = max(val, re)
    return val


def probe(video: str) -> dict:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames:format=duration",
        "-of", "json", video], text=True)
    d = json.loads(out)
    st = d["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    return {"width": int(st["width"]), "height": int(st["height"]), "fps": float(num) / float(den),
            "frames": int(st["nb_read_frames"]), "duration_s": float(d["format"]["duration"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True, help="folder of rendered PNG frames fNNNN.png (final shot)")
    ap.add_argument("--cues", required=True)
    ap.add_argument("--video", help="encoded MP4 to check for frame count, size and duration")
    ap.add_argument("--background", help="frames before the character composite, to verify character relight")
    ap.add_argument("--region", help="x1,y1,x2,y2 used for flash timing (default whole frame)")
    ap.add_argument("--char-region", help="x1,y1,x2,y2 of the character for the relight check")
    ap.add_argument("--black", type=float, default=12.0)
    ap.add_argument("--bright-mean", type=float, default=235.0)
    ap.add_argument("--blown-frac", type=float, default=0.05)
    ap.add_argument("--min-flash-delta", type=float, default=8.0, help="min luma rise at a peak vs the calm level")
    ap.add_argument("--min-relight-delta", type=float, default=4.0, help="min character luma rise at a peak")
    ap.add_argument("--flicker-ratio", type=float, default=3.0)
    ap.add_argument("--flicker-abs", type=float, default=1.0)
    ap.add_argument("--json", help="write the report here")
    args = ap.parse_args()

    cues = json.load(open(args.cues))
    fps = float(cues.get("fps", 30))
    n = int(cues.get("num_frames") or cues.get("frames"))
    failures: list[dict] = []
    report: dict = {"checks": {}}

    def fail(check: str, frames, detail: str):
        failures.append({"check": check, "frames": list(frames), "detail": detail})

    files = load_dir(args.frames)
    missing = [i for i in range(n) if i not in files]
    extra = sorted(i for i in files if i < 0 or i >= n)
    if missing:
        fail("frames", missing, f"{len(missing)} frames missing")
    if extra:
        fail("frames", extra, "unexpected extra frames")
    present = [i for i in range(n) if i in files]
    if not present:
        print("check_code_render: FAIL no frames found")
        return 1

    first = Image.open(files[present[0]])
    W, H = first.size
    cw, ch = cues.get("width"), cues.get("height")
    bad_size = []
    lum, blown, small = {}, {}, {}
    region = None
    reg_mean = {}
    for i in present:
        y = luma(files[i])
        if y.shape != (H, W) or (cw and (W, H) != (int(cw), int(ch))):
            bad_size.append(i)
        if region is None:
            region = parse_region(args.region, W, H)
        lum[i] = float(y.mean())
        blown[i] = float((y >= 252).mean())
        small[i] = cv2.resize(y, (320, 180), interpolation=cv2.INTER_AREA)
        reg_mean[i] = float(y[region[1]:region[3], region[0]:region[2]].mean()) if region else lum[i]
    if bad_size:
        fail("frames", bad_size, f"frame size differs from {cw}x{ch}")
    report["checks"]["frames"] = {"expected": n, "found": len(present), "missing": missing, "extra": extra,
                                  "size": [W, H], "bad_size": bad_size}

    if args.video:
        p = probe(args.video)
        probs = []
        if p["frames"] != n:
            probs.append(f"{p['frames']} frames, expected {n}")
        if (cw and (p["width"], p["height"]) != (int(cw), int(ch))):
            probs.append(f"size {p['width']}x{p['height']}")
        if abs(p["fps"] - fps) > 1e-3:
            probs.append(f"fps {p['fps']} != {fps}")
        if abs(p["duration_s"] - n / fps) > 0.5 / fps + 0.01:
            probs.append(f"duration {p['duration_s']:.3f}s != {n / fps:.3f}s")
        if probs:
            fail("video", [], "; ".join(probs))
        report["checks"]["video"] = p

    # exposure
    black = [i for i in present if lum[i] < args.black]
    bright = [i for i in present if lum[i] > args.bright_mean]
    blownf = [i for i in present if blown[i] > args.blown_frac]
    if black:
        fail("exposure", black, f"black frames (mean luma < {args.black})")
    if bright:
        fail("exposure", bright, f"overbright frames (mean luma > {args.bright_mean})")
    if blownf:
        fail("exposure", blownf, f"blown frames (> {args.blown_frac * 100:.0f}% pixels >= 252)")
    vals = np.array([lum[i] for i in present])
    report["checks"]["exposure"] = {"luma_min": round(float(vals.min()), 2), "luma_max": round(float(vals.max()), 2),
                                    "max_blown_pct": round(max(blown.values()) * 100, 3),
                                    "black": black, "overbright": bright, "blown": blownf}

    # timing
    env = dict(DEFAULT_ENVELOPE)
    env.update(cues.get("envelope") or {})
    events = events_of(cues)
    active = set()
    for e in events:
        pk = int(e["peak_frame"])
        end = pk + int(e.get("duration_frames", 14))
        if e.get("restrike_offset_frames"):
            end = max(end, pk + int(e["restrike_offset_frames"]) + int(env["restrike_frames"]))
        active.update(range(max(0, pk - 2), min(n, end + 3)))
    calm = [i for i in present if i not in active]
    base = float(np.median([reg_mean[i] for i in calm])) if calm else float(np.percentile([reg_mean[i] for i in present], 25))
    timing = []
    for e in events:
        pk = int(e["peak_frame"])
        entry = {"name": e.get("name"), "expected_frame": pk}
        if pk not in reg_mean:
            fail("timing", [pk], f"{e.get('name')}: peak frame missing")
            timing.append(entry)
            continue
        lo, hi = max(0, pk - 3), min(n - 1, pk + 3)
        win = [i for i in range(lo, hi + 1) if i in reg_mean]
        obs = max(win, key=lambda i: reg_mean[i])
        delta = reg_mean[pk] - base
        entry.update({"observed_peak_frame": obs, "frame_error": obs - pk, "luma_delta": round(delta, 2)})
        if obs != pk:
            fail("timing", [pk], f"{e.get('name')}: expected peak on frame {pk}, brightest frame is {obs}")
        if delta < args.min_flash_delta:
            fail("timing", [pk], f"{e.get('name')}: weak flash on frame {pk} (rise {delta:.1f} < {args.min_flash_delta})")
        rs = e.get("restrike_offset_frames")
        if rs:
            rf = pk + int(rs)
            rwin = [i for i in range(rf - 1, rf + 2) if i in reg_mean]
            robs = max(rwin, key=lambda i: reg_mean[i]) if rwin else None
            entry.update({"expected_restrike_frame": rf, "observed_restrike_frame": robs})
            if robs != rf:
                fail("timing", [rf], f"{e.get('name')}: restrike expected on frame {rf}, brightest is {robs}")
        timing.append(entry)
    report["checks"]["timing"] = {"calm_level": round(base, 2), "events": timing}

    # character relight
    if args.background:
        bgf = load_dir(args.background)
        relight = []
        char_l = {}
        mask = None
        if args.char_region:
            x1, y1, x2, y2 = parse_region(args.char_region, W, H)
            mask = np.zeros((H, W), bool)
            mask[y1:y2, x1:x2] = True
        else:
            acc = np.zeros((H, W), np.float32)
            for i in present:
                if i in bgf:
                    acc = np.maximum(acc, np.abs(luma(files[i]) - luma(bgf[i])))
            mask = acc > 8
            if mask.sum() < 50:
                fail("relight", [], "could not find the character area (composite equals background)")
        for i in present:
            y = luma(files[i])
            char_l[i] = float(y[mask].mean()) if mask.any() else 0.0
        ccalm = [char_l[i] for i in calm] or list(char_l.values())
        cbase = float(np.median(ccalm))
        for e in events:
            pk = int(e["peak_frame"])
            if pk not in char_l:
                continue
            d = char_l[pk] - cbase
            relight.append({"name": e.get("name"), "peak_frame": pk, "char_luma_delta": round(d, 2)})
            if d < args.min_relight_delta:
                fail("relight", [pk], f"{e.get('name')}: character not relit on frame {pk} (rise {d:.1f})")
        report["checks"]["relight"] = {"char_pixels": int(mask.sum()), "calm_level": round(cbase, 2), "events": relight}

    # flicker outside event windows
    diffs = {}
    for i in present:
        if i + 1 in small:
            diffs[i + 1] = float(np.abs(small[i + 1] - small[i]).mean())
    flick = []
    calm_d = []
    keys = sorted(diffs)
    for k in keys:
        if k in active or (k - 1) in active:
            continue
        neigh = [diffs[j] for j in keys if abs(j - k) <= 8 and j != k and j not in active and (j - 1) not in active]
        med = float(np.median(neigh)) if neigh else 0.0
        calm_d.append(diffs[k])
        if diffs[k] > max(args.flicker_ratio * med, med + args.flicker_abs):
            flick.append(k)
    if flick:
        fail("flicker", flick, "sudden frame-to-frame change outside event windows")
    report["checks"]["flicker"] = {"calm_change_mean": round(float(np.mean(calm_d)), 3) if calm_d else None,
                                   "calm_change_max": round(float(np.max(calm_d)), 3) if calm_d else None,
                                   "flagged": flick}

    report["failures"] = failures
    report["passed"] = not failures
    if args.json:
        json.dump(report, open(args.json, "w"), indent=2)
    for name, c in report["checks"].items():
        print(f"  {name}: {json.dumps(c)}")
    if failures:
        print(f"check_code_render: FAIL ({len(failures)} problems)")
        for f in failures:
            fr = ",".join(str(x) for x in f["frames"][:40])
            print(f"  {f['check']}: {f['detail']}" + (f" -> frames [{fr}]" if fr else ""))
        return 1
    print("check_code_render: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
