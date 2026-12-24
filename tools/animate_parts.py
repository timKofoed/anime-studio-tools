#!/usr/bin/env python3
"""Animate selected parts of a still panel with local warps and effects.

Reads a JSON config that lists elements (breath, stroke, fire, embers, glow,
and optionally wheel or wing) plus protect boxes for speech bubbles.
Every periodic term should be a whole multiple of the loop duration.

    python animate_parts.py --config panel.json \
        --image PANEL.png --plate PLATE.png --cutout CUT.png \
        --mask MASK.png --output OUT.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_alpha(cutout: str | None, mask: str | None, h: int, w: int) -> np.ndarray:
    alpha = None
    if cutout:
        rgba = cv2.imread(cutout, cv2.IMREAD_UNCHANGED)
        if rgba is None:
            raise FileNotFoundError(cutout)
        if rgba.ndim == 3 and rgba.shape[2] == 4:
            alpha = rgba[:, :, 3].astype(np.float32) / 255.0
        else:
            raise ValueError(f"{cutout} has no alpha channel")
    if mask:
        m = cv2.imread(mask, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise FileNotFoundError(mask)
        binary = (m > 127).astype(np.float32)
        if alpha is None:
            alpha = binary
        else:
            alpha = alpha * binary
    if alpha is None:
        raise ValueError("provide --cutout and/or --mask")
    if alpha.shape != (h, w):
        raise ValueError(
            f"cut-out/mask size {alpha.shape[1]}x{alpha.shape[0]} "
            f"does not match the panel {w}x{h}"
        )
    return alpha


def protect_mask(h: int, w: int, boxes: list) -> np.ndarray:
    prot = np.zeros((h, w), np.float32)
    for box in boxes or []:
        x1, y1, x2, y2 = [int(v) for v in box]
        prot[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 1.0
    return prot


def gaussian_blob(xx, yy, cx, cy, sx, sy) -> np.ndarray:
    return np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)


def periods_ok(duration: float, period: float, label: str) -> bool:
    if period <= 0:
        print(f"warning: {label} period must be > 0", file=sys.stderr)
        return False
    cycles = duration / period
    if abs(cycles - round(cycles)) > 1e-4:
        print(
            f"warning: {label} period {period} s does not divide the "
            f"{duration} s loop ({cycles:.3f} cycles). The join will click.",
            file=sys.stderr,
        )
        return False
    return True


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    return x * x * (3.0 - 2.0 * x)


def fire_noise(xx, yy, t: float, duration: float) -> np.ndarray:
    """Loop-safe two-dimensional noise: every time term is k * 2π t / duration."""
    w = 2.0 * math.pi / duration
    v = np.zeros(xx.shape, np.float32)
    for k, (fx, fy, ph) in enumerate(((0.031, 0.047, 0.3), (0.057, 0.021, 1.7), (0.013, 0.089, 2.9))):
        v += np.sin(xx * fx + ph + w * t * (k + 2)) * np.sin(
            yy * fy + ph * 2 + w * t * (3 * k + 5)
        )
    return v / 3.0


def stroke_amount(t: float, period: float, attack: float) -> float:
    """Fast push, slow return, in 0..1. attack is the push fraction of the period."""
    phase = (t % period) / period
    if phase < attack:
        s = phase / attack
    else:
        s = 1.0 - (phase - attack) / (1.0 - attack)
    return float(smoothstep(s))


def build_character_maps(xx, yy, t, duration, elements):
    """Displacement maps for breath, stroke, wheel and wing, applied to the cut-out."""
    mx = xx.copy()
    my = yy.copy()
    for el in elements:
        kind = el["type"]
        if kind == "breath":
            period = float(el.get("period", duration))
            cx, cy = el["center"]
            sx, sy = el["size"]
            amp = float(el["amplitude"])
            lift = amp * math.sin(2 * math.pi * t / period) * gaussian_blob(xx, yy, cx, cy, sx, sy)
            my = my + lift
        elif kind == "stroke":
            period = float(el["period"])
            cx, cy = el["center"]
            sx, sy = el["size"]
            amp = float(el["amplitude"])
            dx, dy = el.get("direction", [1.0, 0.0])
            attack = float(el.get("attack", 0.3))
            hand = gaussian_blob(xx, yy, cx, cy, sx, sy)
            d = amp * stroke_amount(t, period, attack) * hand
            mx = mx - d * dx
            my = my - d * dy
        elif kind == "wheel":
            period = float(el["period"])
            cx, cy = el["center"]
            radius = float(el.get("radius") or el["size"][0])
            cycles = float(el.get("cycles", 1))
            angle = 2 * math.pi * t * cycles / period
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            blob = gaussian_blob(xx, yy, cx, cy, radius, radius)
            # Inverse rotation of source coordinates around the hub, weighted by the blob.
            rel_x, rel_y = xx - cx, yy - cy
            rx = rel_x * cos_a + rel_y * sin_a + cx
            ry = -rel_x * sin_a + rel_y * cos_a + cy
            mx = mx * (1.0 - blob) + rx * blob
            my = my * (1.0 - blob) + ry * blob
        elif kind == "wing":
            period = float(el["period"])
            cx, cy = el["center"]
            sx, sy = el["size"]
            amp = math.radians(float(el.get("amplitude", 12)))
            angle = amp * math.sin(2 * math.pi * t / period)
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            blob = gaussian_blob(xx, yy, cx, cy, sx, sy)
            rel_x, rel_y = xx - cx, yy - cy
            rx = rel_x * cos_a + rel_y * sin_a + cx
            ry = -rel_x * sin_a + rel_y * cos_a + cy
            mx = mx * (1.0 - blob) + rx * blob
            my = my * (1.0 - blob) + ry * blob
        else:
            continue
    return mx.astype(np.float32), my.astype(np.float32)


def warm_fire_mask(orig: np.ndarray, xx, prot: np.ndarray, el: dict) -> np.ndarray:
    b, g, r = orig[:, :, 0], orig[:, :, 1], orig[:, :, 2]
    x_min = float(el.get("x_min", 0))
    r_min = float(el.get("r_min", 150))
    r_over_b = float(el.get("r_over_b", 70))
    fire = ((r > r_min) & (r > b + r_over_b) & (xx > x_min)).astype(np.uint8)
    dilate = int(el.get("dilate", 9))
    blur = int(el.get("blur", 21)) | 1
    if dilate > 0:
        fire = cv2.dilate(fire, np.ones((dilate, dilate), np.uint8))
    firem = cv2.GaussianBlur(fire.astype(np.float32), (blur, blur), 0)
    return firem * (1.0 - prot)


def apply_fire(frame, orig, xx, yy, t, duration, prot, el):
    firem = el["_mask"]
    dx, dy = el.get("displace", [7, 9])
    n1 = fire_noise(xx, yy, t, duration)
    n2 = fire_noise(xx, yy, t + 5.0, duration)
    fx = (xx + float(dx) * n1 * firem).astype(np.float32)
    fy = (yy + float(dy) * np.abs(n2) * firem).astype(np.float32)
    warped = cv2.remap(frame, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    fa = float(el.get("flicker_a", 0.10))
    fb = float(el.get("flicker_b", 0.06))
    ca = int(el.get("flicker_cycles_a", 7))
    cb = int(el.get("flicker_cycles_b", 11))
    w = 2.0 * math.pi / duration
    fl = 1.0 + fa * math.sin(w * t * ca) + fb * math.sin(w * t * cb + 1.0)
    warped = warped * (1.0 + (fl - 1.0) * 1.5 * firem[..., None])
    out = frame * (1.0 - firem[..., None]) + warped * firem[..., None]
    return out, fl


def apply_glow(frame, xx, prot, fl, el):
    x_start = float(el.get("x_start", 0))
    width = float(el.get("width", 1))
    strength = float(el.get("strength", 0.35))
    color = np.array(el.get("color", [0.4, 0.7, 1.0]), np.float32)
    glow = np.clip((xx - x_start) / width, 0, 1) * (1.0 - prot) * (fl - 1.0) * strength
    return frame * (1.0 + glow[..., None] * color)


def apply_embers(frame, t, duration, prot, rng_state, el, h, w):
    period = float(el.get("life_period", 2.0))
    sway_cycles = int(el.get("sway_cycles", 2))
    count = int(el.get("count", 60))
    px = rng_state["px"]
    py = rng_state["py"]
    vy = rng_state["vy"]
    ph = rng_state["ph"]
    life0 = rng_state["life0"]
    sway = float(el.get("sway", 8))
    color = np.array(el.get("color", [60, 170, 255]), np.float32)
    em = np.zeros((h, w), np.float32)
    for i in range(count):
        life = (life0[i] + t / period) % 1.0
        x = px[i] + sway * math.sin(ph[i] + 2 * math.pi * t * sway_cycles / duration)
        y = py[i] - life * vy[i] * 2.2
        xi, yi = int(x), int(y)
        if 0 <= xi < w and 0 <= yi < h and prot[yi, xi] == 0:
            cv2.circle(
                em,
                (xi, yi),
                1,
                float((1.0 - life) * np.clip(life * 5.0, 0, 1)),
                -1,
                lineType=cv2.LINE_AA,
            )
    em = cv2.GaussianBlur(em, (0, 0), 1.2) * 2.5
    return frame + em[..., None] * color


def init_embers(el, seed: int):
    rng = np.random.default_rng(seed)
    count = int(el.get("count", 60))
    x0, x1 = el.get("x_range", [0, 1])
    y0, y1 = el.get("y_range", [0, 1])
    v0, v1 = el.get("vy_range", [25, 60])
    return {
        "px": rng.uniform(x0, x1, count),
        "py": rng.uniform(y0, y1, count),
        "vy": rng.uniform(v0, v1, count),
        "ph": rng.uniform(0, 2 * math.pi, count),
        "life0": rng.uniform(0, 1, count),
    }


def render_frame(
    t,
    orig,
    plate,
    alpha,
    xx,
    yy,
    duration,
    elements,
    prot,
    ember_states,
):
    mx, my = build_character_maps(xx, yy, t, duration, elements)
    char = cv2.remap(orig, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    ca = cv2.remap(alpha, mx, my, cv2.INTER_LINEAR)[..., None]
    frame = plate * (1.0 - ca) + char * ca
    fl = 1.0
    has_fire = False
    for el in elements:
        if el["type"] == "fire":
            frame, fl = apply_fire(frame, orig, xx, yy, t, duration, prot, el)
            has_fire = True
    for el in elements:
        if el["type"] == "glow":
            if has_fire:
                fl_glow = fl
            else:
                amp = float(el.get("ambient_amp", 0.12))
                cycles = int(el.get("ambient_cycles", 2))
                fl_glow = 1.0 + amp * math.sin(2.0 * math.pi * t * cycles / duration)
            frame = apply_glow(frame, xx, prot, fl_glow, el)
    for idx, el in enumerate(elements):
        if el["type"] == "embers":
            frame = apply_embers(
                frame, t, duration, prot, ember_states[idx], el, orig.shape[0], orig.shape[1]
            )
    return np.clip(frame, 0, 255).astype(np.uint8)


def write_video(path: Path, frames: list[np.ndarray], fps: int) -> tuple[int, int]:
    h, w = frames[0].shape[:2]
    pad_h, pad_w = h % 2, w % 2
    out_h, out_w = h + pad_h, w + pad_w
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{out_w}x{out_h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "16",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    for frame in frames:
        if pad_h or pad_w:
            frame = cv2.copyMakeBorder(frame, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited {rc}")
    return out_w, out_h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, help="JSON config (see panel.json)")
    ap.add_argument("--image", help="still panel (overrides config.image)")
    ap.add_argument("--plate", help="LaMa clean plate (overrides config.plate)")
    ap.add_argument("--cutout", help="RGBA cut-out (overrides config.cutout)")
    ap.add_argument("--mask", help="cleaned character mask (overrides config.mask)")
    ap.add_argument("--output", "-o", required=True, help="output MP4")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    image_path = args.image or cfg.get("image")
    plate_path = args.plate or cfg.get("plate")
    cutout_path = args.cutout or cfg.get("cutout")
    mask_path = args.mask or cfg.get("mask")
    if not image_path or not plate_path:
        print("an --image and a --plate are required (or set them in the config)", file=sys.stderr)
        return 2

    fps = int(cfg.get("fps", 24))
    duration = float(cfg.get("duration", 4.0))
    n = int(round(fps * duration))
    seed = int(cfg.get("seed", 3))
    elements = cfg.get("elements") or []

    for el in elements:
        kind = el["type"]
        if kind in {"breath", "stroke", "wheel", "wing"}:
            periods_ok(duration, float(el.get("period", duration)), kind)
        if kind == "embers":
            periods_ok(duration, float(el.get("life_period", 2.0)), "embers life")
        if kind == "fire":
            for label, key, default in (
                ("fire flicker A", "flicker_cycles_a", 7),
                ("fire flicker B", "flicker_cycles_b", 11),
            ):
                cycles = float(el.get(key, default))
                if abs(cycles - round(cycles)) > 1e-4:
                    print(
                        f"warning: {label} cycles {cycles} should be a whole number so the loop joins",
                        file=sys.stderr,
                    )


    orig_u8 = load_bgr(image_path)
    plate_u8 = load_bgr(plate_path)
    if orig_u8.shape != plate_u8.shape:
        print("image and plate must be the same size", file=sys.stderr)
        return 1
    h, w = orig_u8.shape[:2]
    orig = orig_u8.astype(np.float32)
    plate = plate_u8.astype(np.float32)

    alpha = load_alpha(cutout_path, mask_path, h, w)
    dilate = int(cfg.get("mask_dilate", 5))
    if dilate > 0 and mask_path:
        # Match the test: rembg alpha × a slightly dilated cleaned mask, then a 3 px blur.
        m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) > 127
        grown = cv2.dilate(m.astype(np.uint8), np.ones((dilate, dilate), np.uint8)).astype(np.float32)
        if cutout_path:
            rgba = cv2.imread(cutout_path, cv2.IMREAD_UNCHANGED)
            rembg_a = rgba[:, :, 3].astype(np.float32) / 255.0
            alpha = rembg_a * grown
        else:
            alpha = grown
    blur = int(cfg.get("alpha_blur", 3)) | 1
    if blur >= 3:
        alpha = cv2.GaussianBlur(alpha, (blur, blur), 0)

    prot = protect_mask(h, w, cfg.get("protect") or [])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    ember_states: dict[int, dict] = {}
    has_fire_el = any(el["type"] == "fire" for el in elements)
    if any(el["type"] == "glow" for el in elements) and not has_fire_el:
        print("note: glow element has no fire element; using loop-safe ambient pulse", file=sys.stderr)
    for idx, el in enumerate(elements):
        if el["type"] == "fire":
            el["_mask"] = warm_fire_mask(orig, xx, prot, el)
        if el["type"] == "embers":
            el_seed = int(el.get("seed", seed + idx))
            ember_states[idx] = init_embers(el, el_seed)

    known = {"breath", "stroke", "fire", "embers", "glow", "wheel", "wing"}
    for el in elements:
        if el["type"] not in known:
            print(f"warning: unknown element type {el['type']!r}, skipped", file=sys.stderr)

    frames = []
    for i in range(n):
        t = i / fps
        frames.append(
            render_frame(t, orig, plate, alpha, xx, yy, duration, elements, prot, ember_states)
        )

    wrap = render_frame(duration, orig, plate, alpha, xx, yy, duration, elements, prot, ember_states)
    seam = float(np.mean(np.abs(wrap.astype(np.int16) - frames[0].astype(np.int16))))
    print(f"loop seam  t=0 vs t={duration:g}s  mean abs diff = {seam:.4f}  (near 0 is a clean join)")

    out = Path(args.output)
    out_w, out_h = write_video(out, frames, fps)
    pad_note = f" (padded from {w}x{h} for yuv420p)" if (out_w, out_h) != (w, h) else ""
    print(f"wrote {out}  ({n} frames, {out_w}x{out_h}{pad_note} @ {fps} fps, {duration:g}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
