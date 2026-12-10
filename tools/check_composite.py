#!/usr/bin/env python3
"""Automatic checks for an object composite (companion to check_path_motion.py). No judgement needed:
each check lists the failing frames with a reason, so only those (plus first/middle/last) need a look.

Checks (all from the path JSON, objpath.py):
  removal         the original object is gone from the cleaned base. Elongated objects: straight-edge energy
                  along the object's axis in the removal band, relative to removal_check.object_frame (object
                  present); compact objects: masked template match of the object cut from that frame
  removal_seam    the inpainted patch has no visible edge: gradient on the mask boundary vs just inside/outside
  halo            the pasted object's fringe is not keyed-colour spill or a bright/dark outline
  scale_rotation  the object's measured angle and length follow the plan, with no frame-to-frame jumps

    python check_composite.py path.json --base shot.mp4 --clean base_clean.mp4 \
        --comp comp.mp4 --layer layer/ --out check_comp.json

Output JSON (same shape as check_path_motion.py):
  {"result": "PASS"|"FAIL", "checks": {name: {"ok": bool, ...}},
   "failing": [{"frame": n, "check": name, "reason": "..."}], "look_at": [frames to inspect]}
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
from mvlib import read_frames  # noqa: E402


def grey(f):
    return cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)


def band_mask(spec, w, h):
    from composite_object import removal_mask
    return removal_mask(spec["remove"], w, h)


def line_energy(f, rot, band_r, w, h):
    """Long straight edges parallel to the object's axis inside the band (99th percentile)."""
    g = cv2.warpAffine(grey(f), rot, (w, h))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    e = cv2.blur(gy, (81, 1)) - cv2.blur(gx, (81, 1))
    return float(np.percentile(e[band_r], 99))


def check_removal(spec, base, clean, sprite, anchor, path, w, h, failing):
    """Elongated objects (arrow, spear, sword, beam; sprite aspect >= 4): line energy along the object's axis
    in the removal band, as a share of the same measure on object_frame (object present).
    Compact objects (ball, axe, orb): masked template match of the object, score vs max_score."""
    rc = spec.get("removal_check", {})
    rm = spec["remove"]
    of = int(rc.get("object_frame", rm["frames"][0] - 1))
    fr = rc.get("frames", rm["frames"])
    p0, a0 = path.at(0.0)
    a0 += float(spec["object"].get("angle_offset_deg", 0))
    sa = sprite[..., 3] > 0.5
    ys, xs = np.nonzero(sa)
    aspect = (xs.max() - xs.min() + 1) / max(ys.max() - ys.min() + 1, 1)
    method = rc.get("method", "line" if aspect >= 4 else "template")
    band = band_mask(spec, w, h)
    scores, before = {}, {}
    if method == "line":
        rot = cv2.getRotationMatrix2D((w / 2, h / 2), a0, 1.0)
        band_r = cv2.warpAffine(band, rot, (w, h)) > 0
        ref = line_energy(base[of], rot, band_r, w, h)
        lim = float(rc.get("max_ratio", 0.35))
        for i in range(int(fr[0]), min(int(fr[1]), len(clean) - 1) + 1):
            scores[i] = round(line_energy(clean[i], rot, band_r, w, h) / max(ref, 1e-6), 3)
            before[i] = round(line_energy(base[i], rot, band_r, w, h) / max(ref, 1e-6), 3)
            if scores[i] > lim:
                failing.append(dict(frame=i, check="removal",
                                    reason=f"object-like line still in the band ({scores[i]} of the object frame > {lim})"))
        return dict(ok=all(v <= lim for v in scores.values()), method=method, max_ratio=lim,
                    object_frame=of, cleaned=scores, before_removal=before)
    alpha = objpath.place(sprite, anchor, (p0[0], p0[1]), a0, (w, h))[..., 3]
    ys, xs = np.nonzero(alpha > 0.5)
    x0, x1, y0, y1 = max(xs.min(), 0), min(xs.max() + 1, w), max(ys.min(), 0), min(ys.max() + 1, h)
    tmpl = grey(base[of])[y0:y1, x0:x1]
    tmask = (alpha[y0:y1, x0:x1] > 0.5).astype(np.uint8)
    bys, bxs = np.nonzero(cv2.dilate(band, np.ones((41, 41), np.uint8)))
    sx0, sx1 = max(min(bxs.min(), x0) - 20, 0), min(max(bxs.max(), x1) + 20, w)
    sy0, sy1 = max(min(bys.min(), y0) - 20, 0), min(max(bys.max(), y1) + 20, h)
    lim = float(rc.get("max_score", 0.6))
    for i in range(int(fr[0]), min(int(fr[1]), len(clean) - 1) + 1):
        for src, dst in ((clean, scores), (base, before)):
            r = cv2.matchTemplate(grey(src[i])[sy0:sy1, sx0:sx1], tmpl, cv2.TM_CCOEFF_NORMED, mask=tmask)
            dst[i] = round(float(np.nan_to_num(r, nan=0, posinf=0, neginf=0).max()), 3)
        if scores[i] > lim:
            failing.append(dict(frame=i, check="removal", reason=f"object still matches (score {scores[i]} > {lim})"))
    return dict(ok=all(v <= lim for v in scores.values()), method=method, max_score=lim, object_frame=of,
                cleaned=scores, before_removal=before)


def check_seam(spec, clean, w, h, failing, lim):
    m = (band_mask(spec, w, h) > 0).astype(np.uint8)
    k = lambda n: np.ones((n, n), np.uint8)
    ring = cv2.dilate(m, k(5)) - cv2.erode(m, k(5))
    inner = cv2.erode(m, k(7)) - cv2.erode(m, k(15))
    outer = cv2.dilate(m, k(15)) - cv2.dilate(m, k(7))
    res = {}
    f0, f1 = spec["remove"]["frames"]
    for i in range(f0, min(f1, len(clean) - 1) + 1):
        g = grey(clean[i])
        mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
        ref = max(mag[inner > 0].mean() if inner.any() else 0, mag[outer > 0].mean(), 1.0)
        res[i] = round(float(mag[ring > 0].mean() / ref), 2)
        if res[i] > lim:
            failing.append(dict(frame=i, check="removal_seam", reason=f"edge along the patch border (ratio {res[i]} > {lim})"))
    return dict(ok=all(v <= lim for v in res.values()), max_ratio=lim, ratio=res)


def load_layer(d, i):
    p = os.path.join(d, f"frame_{i:04d}.png")
    return cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None


def check_halo(spec, comp, layer_dir, frames, failing, spill_lim, luma_lim):
    res = {}
    for i in frames:
        L = load_layer(layer_dir, i)
        if L is None or i >= len(comp):
            continue
        a = L[..., 3].astype(np.float32) / 255
        body = (a > 0.6).astype(np.uint8)
        if body.sum() < 20:
            continue
        near = cv2.dilate(body, np.ones((7, 7), np.uint8)) > 0
        fringe = near & (a > 0.05) & (a <= 0.6)
        outside = (cv2.dilate(body, np.ones((13, 13), np.uint8)) > 0) & (a <= 0.02)
        if fringe.sum() < 10 or outside.sum() < 10:
            continue
        c = comp[i].astype(np.float32)
        b, g, r = c[..., 0], c[..., 1], c[..., 2]
        spill_g = float((g - np.maximum(r, b))[fringe].mean())
        spill_m = float((np.minimum(r, b) - g)[fringe].mean())
        lum = grey(comp[i])
        halo = float(lum[fringe].mean() - max(lum[outside].mean(), lum[body > 0].mean()))
        dark = float(min(lum[outside].mean(), lum[body > 0].mean()) - lum[fringe].mean())
        res[i] = dict(spill=round(max(spill_g, spill_m), 1), bright_halo=round(halo, 1), dark_halo=round(dark, 1))
        why = []
        if max(spill_g, spill_m) > spill_lim:
            why.append(f"key-colour spill {max(spill_g, spill_m):.0f} > {spill_lim}")
        if halo > luma_lim:
            why.append(f"bright outline {halo:.0f} > {luma_lim}")
        if dark > luma_lim:
            why.append(f"dark outline {dark:.0f} > {luma_lim}")
        if why:
            failing.append(dict(frame=i, check="halo", reason="; ".join(why)))
    return dict(ok=not any(f["check"] == "halo" for f in failing), spill_max=spill_lim, luma_max=luma_lim, frames=res)


def axis_stats(alpha, w, h):
    m = alpha > 0.5
    ys, xs = np.nonzero(m)
    if len(xs) < 20:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    ev, evec = np.linalg.eigh(cov)
    v = evec[:, 1]
    ang = float(np.degrees(np.arctan2(v[1], v[0])))
    proj = (pts - c) @ v
    length = float(np.percentile(proj, 99.5) - np.percentile(proj, 0.5))
    edge = xs.min() <= 1 or ys.min() <= 1 or xs.max() >= w - 2 or ys.max() >= h - 2
    return dict(angle=ang, length=length, at_edge=bool(edge))


def adiff(a, b):  # axis angle difference modulo 180
    d = (a - b) % 180
    return min(d, 180 - d)


def check_scale_rotation(spec, layer_dir, sprite, anchor, w, h, failing, max_deg, max_jump, len_rng, len_jump):
    _, pl = objpath.plan(spec)
    res, prev = {}, None
    for p in pl:
        i = p["frame"]
        L = load_layer(layer_dir, i)
        if L is None:
            continue
        got = axis_stats(L[..., 3].astype(np.float32) / 255, w, h)
        exp = axis_stats(objpath.place(sprite, anchor, (p["x"], p["y"]), p["angle"], (w, h))[..., 3], w, h)
        if got is None:
            if exp is not None and not exp["at_edge"]:
                failing.append(dict(frame=i, check="scale_rotation", reason="object missing"))
            prev = None
            continue
        row = dict(angle=round(got["angle"], 1), length=round(got["length"], 1), at_edge=got["at_edge"])
        why = []
        if exp:
            row["exp_angle"], row["exp_length"] = round(exp["angle"], 1), round(exp["length"], 1)
            if adiff(got["angle"], exp["angle"]) > max_deg:
                why.append(f"angle {got['angle']:.1f} vs planned {exp['angle']:.1f}")
            if not got["at_edge"] and not exp["at_edge"]:
                q = got["length"] / max(exp["length"], 1)
                row["length_ratio"] = round(q, 2)
                if not (len_rng[0] <= q <= len_rng[1]):
                    why.append(f"length {q:.2f}x planned")
        if prev is not None:
            if adiff(got["angle"], prev[0]["angle"]) - (adiff(exp["angle"], prev[1]["angle"]) if exp and prev[1] else 0) > max_jump:
                why.append(f"rotation jump {adiff(got['angle'], prev[0]['angle']):.1f} deg")
            if not got["at_edge"] and not prev[0]["at_edge"]:
                q = got["length"] / max(prev[0]["length"], 1)
                if not (1 / len_jump <= q <= len_jump):
                    why.append(f"scale jump x{q:.2f}")
        if why:
            failing.append(dict(frame=i, check="scale_rotation", reason="; ".join(why)))
        res[i] = row
        prev = (got, exp)
    return dict(ok=not any(f["check"] == "scale_rotation" for f in failing), frames=res,
                limits=dict(max_deg=max_deg, max_jump=max_jump, length_ratio=len_rng, length_jump=len_jump))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--base", required=True, help="original shot (with the model's own object)")
    ap.add_argument("--clean", help="base after removal (composite_object.py --clean-out)")
    ap.add_argument("--comp", help="the composite")
    ap.add_argument("--layer", help="object layer frames (composite_object.py --layer-out)")
    ap.add_argument("--seam-max", type=float, default=1.6)
    ap.add_argument("--spill-max", type=float, default=12)
    ap.add_argument("--halo-max", type=float, default=40)
    ap.add_argument("--max-deg", type=float, default=5)
    ap.add_argument("--max-jump", type=float, default=8)
    ap.add_argument("--length-range", default="0.85,1.8", help="measured/planned length (blur lengthens)")
    ap.add_argument("--length-jump", type=float, default=1.35)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    spec = objpath.load_spec(a.spec)
    base_dir = os.path.dirname(os.path.abspath(a.spec))
    w, h = spec["canvas"]
    sprite, anchor = objpath.load_sprite(spec, base_dir)
    path, pl = objpath.plan(spec)
    base = read_frames(a.base, size=(w, h))
    failing, checks = [], {}
    if spec.get("remove") and a.clean:
        clean = read_frames(a.clean, size=(w, h))
        if len(clean) != len(base):
            failing.append(dict(frame=len(clean), check="inputs",
                                reason=f"--clean has {len(clean)} frames, --base {len(base)} (unfinished or wrong file)"))
            checks["inputs"] = dict(ok=False)
        checks["removal"] = check_removal(spec, base, clean, sprite, anchor, path, w, h, failing)
        checks["removal_seam"] = check_seam(spec, clean, w, h, failing, a.seam_max)
    if a.layer:
        frames = [p["frame"] for p in pl]
        if a.comp:
            comp = read_frames(a.comp, size=(w, h))
            if len(comp) != len(base):
                failing.append(dict(frame=len(comp), check="inputs",
                                    reason=f"--comp has {len(comp)} frames, --base {len(base)}"))
                checks["inputs"] = dict(ok=False)
            checks["halo"] = check_halo(spec, comp, a.layer, frames, failing, a.spill_max, a.halo_max)
        lr = [float(v) for v in a.length_range.split(",")]
        checks["scale_rotation"] = check_scale_rotation(spec, a.layer, sprite, anchor, w, h, failing,
                                                        a.max_deg, a.max_jump, lr, a.length_jump)
    for name, c in checks.items():  # a check that measured nothing must not pass
        data = c.get("cleaned", c.get("ratio", c.get("frames", True)))
        if isinstance(data, dict) and not data and name != "halo":
            c["ok"] = False
            failing.append(dict(frame=-1, check=name, reason="nothing measured (empty or unreadable input)"))
    ok = bool(checks) and all(c["ok"] for c in checks.values())
    move = [p["frame"] for p in pl]
    look = sorted({move[0], move[len(move) // 2], move[-1]} | {f["frame"] for f in failing})
    rep = dict(result="PASS" if ok else "FAIL", checks=checks, failing=sorted(failing, key=lambda f: f["frame"]),
               look_at=look)
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(rep["result"], "-", ", ".join(f"{k}={'ok' if v['ok'] else 'FAIL'}" for k, v in checks.items()),
          f"| look at frames {look}")
    for f in rep["failing"]:
        print(f"  frame {f['frame']}: {f['check']}: {f['reason']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
