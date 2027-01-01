#!/usr/bin/env python3
"""cue_relight_composite.py - put a character (still cut-out or keyed clip) in front of
code-rendered background frames and relight it from the same cues.json that drove the
background, so flashes land on the same frames in both layers.

Character input (one of):
  --cutout CHAR.png            RGBA still (e.g. from cutout.py); optional slow push-in,
                               drift and breathing keep a still from looking frozen
  --char-frames DIR            RGBA PNG sequence of a keyed clip (f%04d.png), e.g. an
                               image-to-video clip keyed to alpha; --char-offset shifts it
  --char-frames-from N         (with --char-frames) first character frame used for output frame 0

Background: --bg DIR of PNG frames f%04d.png (from render_code_frames.mjs).

Outputs (lossless PNG):
  --out DIR        composite, character only (use this with check_matte_leak.py vs --bg)
  --final-dir DIR  optional: --out plus foreground layers (--fg-frames additive/alpha PNG
                   sequence, and/or --fg-rain procedural foreground rain)

Relighting per frame, from the cue envelope (same formula as the example storm page):
  - ambient grade (--grade R,G,B multipliers) so the character sits in the scene's light
  - passive rim light from one side (--rim-dir DX,DY)
  - during an event: multiplicative lift (stronger on bright/specular areas) plus a
    directional rim on the silhouette edges facing the event origin (event x,y)
  - emissive areas (saturated red glow by default, or --emissive-mask) keep their own light
Pixels with alpha 0 are copied unchanged from the background, so nothing leaks outside
the silhouette.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from PIL import Image

DEFAULT_ENVELOPE = {
    "pre_level": 0.22, "hold_level": 0.86, "decay": 0.32,
    "restrike_level": 0.82, "restrike_decay": 0.36, "restrike_frames": 10,
}


def list_frames(d: str) -> list[str]:
    files = [f for f in glob.glob(os.path.join(d, "*.png"))]
    def key(p):
        m = re.findall(r"\d+", os.path.basename(p))
        return int(m[-1]) if m else -1
    return sorted(files, key=key)


def frame_index(p: str) -> int:
    m = re.findall(r"\d+", os.path.basename(p))
    return int(m[-1]) if m else -1


def cue_events(cues: dict) -> list[dict]:
    evs = cues.get("events")
    if evs is None:  # tolerate the older "strikes" key
        evs = cues.get("strikes", [])
    out = []
    for e in evs:
        e = dict(e)
        if "x" not in e and "x_norm" in e:
            e["x"] = e["x_norm"]
        e.setdefault("x", 0.5)
        e.setdefault("y", 0.74)
        if "restrike_offset_frames" not in e and e.get("double_strike") and e.get("restrike_offset_frames") is None:
            pass
        out.append(e)
    return out


def event_envelope(e: dict, env: dict, f: int) -> float:
    """Envelope of one event at frame f: 0 outside, 1 at the peak frame."""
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


def cue_state(cues: dict, f: int) -> tuple[float, float, float]:
    """Strongest active event at frame f -> (level 0..1+, origin x, origin y)."""
    env = dict(DEFAULT_ENVELOPE)
    env.update(cues.get("envelope") or {})
    best, bx, by = 0.0, 0.5, 0.74
    for e in cue_events(cues):
        lvl = event_envelope(e, env, f) * float(e.get("intensity", 1.0))
        if lvl > best:
            best, bx, by = lvl, float(e["x"]), float(e.get("y", 0.74))
    return best, bx, by


def clean_alpha(a: np.ndarray, keep_largest: bool, min_area_frac: float) -> np.ndarray:
    if keep_largest:
        binary = (a > 0.15).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            big = areas.max()
            keep = np.zeros_like(binary, dtype=np.float32)
            for i, ar in enumerate(areas, start=1):
                if ar >= min_area_frac * big:
                    keep[labels == i] = 1.0
            keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            a = a * keep
    t = np.clip((a - 0.05) / 0.80, 0.0, 1.0)
    a = t * t * (3.0 - 2.0 * t)
    a[a < 0.005] = 0.0
    return a


def decontaminate(rgb: np.ndarray, a: np.ndarray, bg: float) -> np.ndarray:
    edge = (a > 0.0) & (a < 0.99)
    if not edge.any() or bg is None:
        return rgb
    for c in range(3):
        ch = rgb[:, :, c]
        dec = np.clip((ch[edge] - (1.0 - a[edge]) * bg) / np.maximum(a[edge], 0.15), 0.0, 1.0)
        w = 1.0 - a[edge]
        ch[edge] = ch[edge] * (1.0 - w * 0.85) + dec * (w * 0.85)
        rgb[:, :, c] = ch
    return rgb


def char_maps(rgba: np.ndarray, opt: dict):
    rgb = rgba[:, :, :3].copy()
    a = clean_alpha(rgba[:, :, 3].copy(), opt["keep_largest"], opt["min_area_frac"])
    if opt["fade_edge"]:
        # taper alpha at a straight crop edge of the source art (e.g. "right:4")
        side, n = opt["fade_edge"].split(":")
        n = int(n)
        ramp = np.linspace(1.0, 0.0, n + 1, dtype=np.float32)[1:][::-1]  # 0 at the edge
        if side == "right":
            a[:, -n:] *= ramp[::-1][None, :]
        elif side == "left":
            a[:, :n] *= ramp[None, :]
        elif side == "top":
            a[:n, :] *= ramp[:, None]
        elif side == "bottom":
            a[-n:, :] *= ramp[::-1][:, None]
        else:
            raise SystemExit("--fade-edge must be left|right|top|bottom:N")
    if opt["decontaminate"] is not None:
        rgb = decontaminate(rgb, a, opt["decontaminate"])
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    if opt["emissive_mask"] is not None:
        emissive = opt["emissive_mask"]
    elif opt["emissive"] == "red":
        red_excess = r - np.maximum(g, b)
        emissive = np.clip((red_excess - 0.16) / 0.25, 0.0, 1.0) * np.clip((r - 0.30) / 0.35, 0.0, 1.0)
        red_dil = cv2.dilate((emissive > 0.35).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        hot = np.clip((luma - 0.72) / 0.22, 0.0, 1.0) * red_dil
        emissive = np.clip(emissive + hot * 0.9, 0.0, 1.0) * (a > 0.2)
    else:
        emissive = np.zeros_like(a)
    # close small interior holes (tattered cloth) before finding the outer silhouette
    closed = cv2.morphologyEx((a > 0.5).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))).astype(np.float32)
    ab = cv2.GaussianBlur(closed, (0, 0), sigmaX=4.5)
    nx = -cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=5)
    ny = -cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=5)
    nm = np.sqrt(nx * nx + ny * ny) + 1e-6
    nx, ny = nx / nm, ny / nm
    er = cv2.erode(closed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    er = cv2.GaussianBlur(er, (0, 0), sigmaX=5.0)
    H = a.shape[0]
    y_fade = np.clip(1.0 - (np.linspace(0.0, 1.0, H, dtype=np.float32) - 0.78) / 0.22, 0.25, 1.0)[:, None]
    rim = np.clip(closed - er, 0.0, 1.0) * (a > 0.05) * y_fade
    spec = np.clip((luma - 0.28) / 0.45, 0.0, 1.0) * (1.0 - emissive)
    return rgb, a, emissive, nx, ny, rim, spec


def load_rgba(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"), dtype=np.float32) / 255.0


def fg_rain(h: int, w: int, t: float, flash: float, seed: int = 777) -> np.ndarray:
    rain = np.zeros((h, w), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n = 140
    x0 = rng.uniform(-0.2, 1.2, n); y0 = rng.uniform(0.0, 1.0, n)
    spd = rng.uniform(1.55, 2.35, n); length = rng.uniform(55.0, 115.0, n)
    bright = rng.uniform(0.22, 0.55, n)
    wind = 0.22
    s = h / 1080.0
    for i in range(n):
        yf = (y0[i] + t * spd[i]) % 1.2 - 0.1
        xf = (x0[i] - yf * wind) % 1.2 - 0.1
        px1, py1 = int(xf * w), int(yf * h)
        px2, py2 = int(px1 - length[i] * s * wind), int(py1 + length[i] * s)
        cv2.line(rain, (px1, py1), (px2, py2), float(bright[i] * (0.42 + 0.85 * flash)), 1, cv2.LINE_AA)
    return rain


G: dict = {}


def init_worker(opt: dict):
    G["opt"] = opt
    G["cues"] = json.load(open(opt["cues"]))
    G["bg"] = {frame_index(p): p for p in list_frames(opt["bg"])}
    if opt["cutout"]:
        G["still"] = load_rgba(opt["cutout"])
        G["still_maps"] = char_maps(G["still"], opt)
    if opt["char_frames"]:
        G["char"] = {frame_index(p): p for p in list_frames(opt["char_frames"])}
    if opt["fg_frames"]:
        G["fg"] = {frame_index(p): p for p in list_frames(opt["fg_frames"])}
    if opt["emissive_mask_path"]:
        m = np.array(Image.open(opt["emissive_mask_path"]).convert("L"), dtype=np.float32) / 255.0
        opt["emissive_mask"] = m


def process(f: int):
    opt = G["opt"]
    cues = G["cues"]
    fps = float(cues.get("fps", 30))
    t = f / fps
    dur_s = float(cues.get("duration_s") or (cues.get("num_frames", 1) / fps))
    bg_u8 = np.array(Image.open(G["bg"][f]).convert("RGB"))
    H, W = bg_u8.shape[:2]
    flash, ex, ey = cue_state(cues, f)

    if opt["cutout"]:
        maps = G["still_maps"]
        src_h, src_w = maps[0].shape[:2]
        frac = min(1.0, t / max(dur_s, 1e-6))
        scale = opt["scale"] * (1.0 + opt["push"] * frac)
    else:
        cf = f + opt["char_offset"]
        keys = G["char"]
        if cf not in keys:
            cf = min(keys, key=lambda k: abs(k - cf))
        maps = char_maps(load_rgba(keys[cf]), opt)
        src_h, src_w = maps[0].shape[:2]
        scale = opt["scale"]
    if opt["height"]:
        scale *= opt["height"] / src_h
    new_h = max(1, int(round(src_h * scale)))
    new_w = max(1, int(round(src_w * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    rgb, a, em, nx, ny, rim, spec = [cv2.resize(m, (new_w, new_h), interpolation=interp) for m in maps]
    a[a < 0.015] = 0.0

    grade = opt["grade"]
    lit = np.empty_like(rgb)
    for c in range(3):
        lit[:, :, c] = np.power(rgb[:, :, c], opt["grade_gamma"][c]) * grade[c]

    rdx, rdy = opt["rim_dir"]
    rl = math.hypot(rdx, rdy) + 1e-6
    moon = np.clip(nx * rdx / rl + ny * rdy / rl, 0.0, 1.0)
    rc = opt["rim_color"]
    for c in range(3):
        lit[:, :, c] += rim * moon * rc[c] * opt["rim_strength"]

    if flash > 0.005:
        cx = opt["char_x"]
        # light comes from the event, always from above the character
        dx, dy = ex - cx, -max(0.55, ey)
        dl = math.hypot(dx, dy) + 1e-6
        ldx, ldy = dx / dl, dy / dl
        facing = np.clip(nx * ldx + ny * ldy, 0.0, 1.0)
        sky = np.clip(-ny, 0.0, 1.0)
        rim_strength = rim * (0.28 * sky + 0.95 * facing) * flash
        lift = flash * (opt["lift"] + opt["spec_lift"] * spec)
        fc = opt["flash_color"]
        gains = opt["lift_tint"]
        for c in range(3):
            lit[:, :, c] = lit[:, :, c] * (1.0 + lift * gains[c]) + rim_strength * fc[c]

    if opt["emissive"] != "none" or opt["emissive_mask_path"]:
        pulse = 1.0 + 0.08 * math.sin(t * 9.5) + 0.05 * math.sin(t * 23.0) if opt["emissive_pulse"] else 1.0
        em_rgb = np.clip(rgb * (1.12 * pulse), 0.0, 1.0)
        w3 = em[:, :, None]
        lit = np.clip(lit * (1.0 - w3) + em_rgb * w3, 0.0, 1.0)
    else:
        lit = np.clip(lit, 0.0, 1.0)

    if opt["cutout"]:
        drift = opt["drift"] * math.sin(t * 0.35) * (W / 1920.0)
        bob = opt["breath"] * math.sin(t * 1.35) * (H / 1080.0)
    else:
        drift = bob = 0.0
    x_center = int(round(W * opt["char_x"] + drift))
    x0 = x_center - new_w // 2
    if opt["anchor"] == "bottom":
        y0 = H - new_h + int(round(opt["bottom_crop"] * (H / 1080.0))) + int(round(bob))
    else:
        y0 = int(round(H * opt["char_y"])) + int(round(bob))

    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw = min(new_w - sx0, W - dx0)
    ch = min(new_h - sy0, H - dy0)
    comp = bg_u8.copy()
    if cw > 0 and ch > 0:
        roi_bg = bg_u8[dy0:dy0 + ch, dx0:dx0 + cw].astype(np.float32) / 255.0
        roi_fg = lit[sy0:sy0 + ch, sx0:sx0 + cw]
        roi_a = a[sy0:sy0 + ch, sx0:sx0 + cw]
        nz = roi_a > 0.0
        out = roi_bg.copy()
        a3 = roi_a[nz, None]
        out[nz] = roi_fg[nz] * a3 + roi_bg[nz] * (1.0 - a3)
        out_u8 = np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
        out_u8[~nz] = bg_u8[dy0:dy0 + ch, dx0:dx0 + cw][~nz]
        comp[dy0:dy0 + ch, dx0:dx0 + cw] = out_u8
    Image.fromarray(comp).save(os.path.join(opt["out"], f"f{f:04d}.png"), compress_level=1)

    if opt["final_dir"]:
        fin = comp.astype(np.float32) / 255.0
        if opt["fg_frames"]:
            keys = G["fg"]
            k = f if f in keys else min(keys, key=lambda q: abs(q - f))
            fg = load_rgba(keys[k])
            if fg.shape[:2] != (H, W):
                fg = cv2.resize(fg, (W, H), interpolation=cv2.INTER_AREA)
            if opt["fg_mode"] == "add":
                fin = fin + fg[:, :, :3] * fg[:, :, 3:4]
            else:
                fin = fg[:, :, :3] * fg[:, :, 3:4] + fin * (1.0 - fg[:, :, 3:4])
        if opt["fg_rain"]:
            rain = fg_rain(H, W, t, flash)
            col = np.array([0.55 + 0.35 * flash, 0.68 + 0.27 * flash, 0.85 + 0.15 * flash], np.float32)
            fin = fin + rain[:, :, None] * col[None, None, :] * 0.45
        fin_u8 = np.clip(np.rint(np.clip(fin, 0, 1) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(fin_u8).save(os.path.join(opt["final_dir"], f"f{f:04d}.png"), compress_level=1)
    return f


def floats(s: str, n: int = 3) -> list[float]:
    v = [float(x) for x in s.split(",")]
    if len(v) != n:
        raise argparse.ArgumentTypeError(f"expected {n} comma-separated numbers: {s}")
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bg", required=True, help="background PNG frames (fNNNN.png)")
    ap.add_argument("--cues", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cutout", help="RGBA still cut-out")
    src.add_argument("--char-frames", help="folder of RGBA PNG frames of a keyed clip")
    ap.add_argument("--char-offset", type=int, default=0, help="character frame = output frame + offset")
    ap.add_argument("--out", required=True, help="composite PNG frames (character only)")
    ap.add_argument("--final-dir", help="also write composite + foreground layers here")
    ap.add_argument("--fg-frames", help="foreground RGBA PNG sequence (rain, particles, magic)")
    ap.add_argument("--fg-mode", choices=["add", "over"], default="add")
    ap.add_argument("--fg-rain", action="store_true", help="add procedural foreground rain to --final-dir")
    ap.add_argument("--scale", type=float, default=1.0, help="character scale relative to its source pixels")
    ap.add_argument("--height", type=int, help="scale the character to this pixel height instead")
    ap.add_argument("--char-x", type=float, default=0.5, help="character centre x (0..1 of frame width)")
    ap.add_argument("--char-y", type=float, default=0.0, help="character top y (0..1) when --anchor top")
    ap.add_argument("--anchor", choices=["bottom", "top"], default="bottom")
    ap.add_argument("--bottom-crop", type=float, default=18, help="px of the character below the bottom edge (anchor bottom)")
    ap.add_argument("--push", type=float, default=0.0, help="still: extra scale over the clip (0.05 = +5 percent)")
    ap.add_argument("--drift", type=float, default=0.0, help="still: horizontal drift amplitude in px")
    ap.add_argument("--breath", type=float, default=0.0, help="still: vertical bob amplitude in px")
    ap.add_argument("--grade", default="1,1,1", help="ambient multipliers R,G,B")
    ap.add_argument("--grade-gamma", default="1,1,1")
    ap.add_argument("--rim-dir", default="-0.75,-0.65", help="passive rim light direction DX,DY (image coords, y down)")
    ap.add_argument("--rim-color", default="0.14,0.21,0.34")
    ap.add_argument("--rim-strength", type=float, default=1.0)
    ap.add_argument("--flash-color", default="0.72,0.88,1.15", help="rim colour added during events")
    ap.add_argument("--lift", type=float, default=0.48, help="multiplicative lift during events")
    ap.add_argument("--spec-lift", type=float, default=0.85, help="extra lift on bright areas")
    ap.add_argument("--lift-tint", default="0.80,0.98,1.25")
    ap.add_argument("--emissive", choices=["red", "none"], default="red", help="keep saturated red glows self-lit")
    ap.add_argument("--emissive-mask", dest="emissive_mask_path", help="L mask of self-lit areas (cut-out resolution)")
    ap.add_argument("--no-emissive-pulse", dest="emissive_pulse", action="store_false")
    ap.add_argument("--keep-largest", action="store_true", help="drop small disconnected alpha components")
    ap.add_argument("--min-area-frac", type=float, default=0.01)
    ap.add_argument("--fade-edge", help="fade the alpha over N px at a straight crop edge: left|right|top|bottom:N")
    ap.add_argument("--decontaminate", type=float, help="background grey level (0..1) of the source sheet to remove from edge pixels")
    ap.add_argument("--frames", help="comma list of output frames (default all background frames)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    opt = vars(args).copy()
    opt["grade"] = floats(args.grade)
    opt["grade_gamma"] = floats(args.grade_gamma)
    opt["rim_dir"] = floats(args.rim_dir, 2)
    opt["rim_color"] = floats(args.rim_color)
    opt["flash_color"] = floats(args.flash_color)
    opt["lift_tint"] = floats(args.lift_tint)
    opt["emissive_mask"] = None
    os.makedirs(args.out, exist_ok=True)
    if args.final_dir:
        os.makedirs(args.final_dir, exist_ok=True)
    bg = list_frames(args.bg)
    if not bg:
        raise SystemExit(f"no PNG frames in {args.bg}")
    frames = [int(x) for x in args.frames.split(",")] if args.frames else [frame_index(p) for p in bg]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, args.workers), initializer=init_worker, initargs=(opt,)) as ex:
        done = 0
        for _ in ex.map(process, frames, chunksize=4):
            done += 1
            if done % 60 == 0 or done == len(frames):
                dt = time.perf_counter() - t0
                print(f"composited {done}/{len(frames)} ({dt:.1f}s, {dt * 1000 / done:.1f} ms/frame)", flush=True)
    total = time.perf_counter() - t0
    stats = {"frames": len(frames), "workers": args.workers, "wall_total_s": round(total, 2),
             "effective_ms_per_frame": round(total * 1000 / len(frames), 1)}
    json.dump(stats, open(os.path.join(args.final_dir or args.out, "composite_stats.json"), "w"), indent=2)
    print("DONE " + json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
