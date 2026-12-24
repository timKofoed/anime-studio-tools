#!/usr/bin/env python3
"""Deterministic matte / bounding-box leak check for composites.

Compares composited frames against the original plate frames and proves, with
numbers, whether anything changed outside the composited element: a faint dark
or bright rectangle where a keyed layer sat, alpha bleed past the silhouette,
or a seam on a paste border.

    # lossless pre-encode frames (PNG folder) or a lossless video
    python check_matte_leak.py --comp pre/ --plate plate/ --sample 8

    # an encoded MP4: allow codec noise, judge by low-frequency steps instead
    python check_matte_leak.py --comp final.mp4 --plate source.mp4 --frames 22,42,65 --allow-codec-noise \
        --diff-sheet work/leak_sheet.png --json work/leak.json

Per checked frame:
  1. changed = max-channel |comp - plate| > --threshold (default 0 for lossless
     frames, 3 with --allow-codec-noise). The ROI is the bounding box of the
     changed pixels, expanded by --expand px.
  2. The ROI perimeter band (--band px) is measured, skipping sides that lie on
     the frame border (an element entering from off-screen is clipped there).
     Raw perimeter max/mean diff catches bleed past the ROI.
  3. Signed low-frequency step: Gaussian-blurred signed luminance difference
     (comp - plate), median on the perimeter band minus median in a ring just
     outside the ROI. Codec noise averages out; a level shift does not.
  4. Rectangular box: a keyed layer whose background carries tiny residual
     alpha tints its whole rectangle, so the leak's own bounding box grows to
     the rectangle and steps 2-3 see nothing. Straight axis-aligned edges in
     the signed difference are therefore searched for directly: four sides
     (at least three, when the layer runs off-screen) with a consistent
     same-sign step between the inside and the outside of the rectangle. A
     solid rectangular object is also a rectangle, so a box only counts as a
     leak when its step is faint (<= --box-faint-max levels) or small compared
     with the strongest change in the frame (< 35 % of its p99.9).
  5. Lossless mode also requires every pixel outside the ROI to equal the plate.

Exit 0 = PASS, 1 = FAIL (failing frames and metrics are printed), 2 = bad input.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _natkey(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _seq_files(spec: str) -> list[str] | None:
    if os.path.isdir(spec):
        files = [f for f in glob.glob(os.path.join(spec, "*")) if os.path.splitext(f)[1].lower() in IMG_EXT]
        return sorted(files, key=_natkey) or None
    if "%" in spec or "*" in spec:
        pat = re.sub(r"%0?\d*d", "*", spec)
        return sorted(glob.glob(pat), key=_natkey) or None
    return None


def load_source(spec: str, tmp: str, tag: str) -> list[str]:
    """Return a list of image paths: a sequence, one image, or decoded video frames."""
    seq = _seq_files(spec)
    if seq:
        return seq
    if not os.path.exists(spec):
        raise FileNotFoundError(spec)
    if os.path.splitext(spec)[1].lower() in IMG_EXT:
        if cv2.imread(spec, cv2.IMREAD_COLOR) is None:
            raise ValueError(f"could not read image {spec}")
        return [spec]
    out = os.path.join(tmp, tag)
    os.makedirs(out, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", spec, "-vsync", "0", os.path.join(out, "f%06d.png")],
        check=True,
    )
    files = sorted(glob.glob(os.path.join(out, "*.png")))
    if not files:
        raise ValueError(f"no frames decoded from {spec}")
    return files


def get_frame(src: list[str], i: int) -> np.ndarray:
    img = cv2.imread(src[i], cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read frame {src[i]}")
    return img


def pick_frames(n: int, frames: str | None, sample: int | None) -> list[int]:
    if frames:
        idx = sorted({int(t) for t in frames.split(",") if t.strip() != ""})
        bad = [i for i in idx if i < 0 or i >= n]
        if bad:
            raise ValueError(f"frame indices out of range 0..{n - 1}: {bad}")
        return idx
    k = sample if sample and sample > 0 else min(n, 8)
    if k >= n:
        return list(range(n))
    return sorted({int(round(v)) for v in np.linspace(0, n - 1, k)})


def changed_bbox(d: np.ndarray, thr: float):
    ys, xs = np.where(d > thr)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_box(box, e: int, h: int, w: int):
    x1, y1, x2, y2 = box
    return max(0, x1 - e), max(0, y1 - e), min(w, x2 + e), min(h, y2 + e)


def perimeter_sides(shape, box, band: int, clipped: dict) -> dict:
    """Boolean mask per ROI side's perimeter band; clipped sides omitted."""
    h, w = shape
    x1, y1, x2, y2 = box
    sides = {}
    if not clipped["top"]:
        m = np.zeros((h, w), bool); m[y1 : min(y2, y1 + band), x1:x2] = True; sides["top"] = m
    if not clipped["bottom"]:
        m = np.zeros((h, w), bool); m[max(y1, y2 - band) : y2, x1:x2] = True; sides["bottom"] = m
    if not clipped["left"]:
        m = np.zeros((h, w), bool); m[y1:y2, x1 : min(x2, x1 + band)] = True; sides["left"] = m
    if not clipped["right"]:
        m = np.zeros((h, w), bool); m[y1:y2, max(x1, x2 - band) : x2] = True; sides["right"] = m
    return sides


def outside_reference(shape, roi, margin: int) -> np.ndarray:
    """Ring just outside the ROI (falls back to everything outside the ROI)."""
    h, w = shape
    x1, y1, x2, y2 = roi
    outer = np.zeros((h, w), bool)
    ox1, oy1, ox2, oy2 = max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin)
    outer[oy1:oy2, ox1:ox2] = True
    outer[y1:y2, x1:x2] = False
    if outer.sum() < 16:
        outer = np.ones((h, w), bool)
        outer[y1:y2, x1:x2] = False
    return outer


# ---------------------------------------------------------------- rectangular box
def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of True down axis 0 of a 2-D mask -> (column, start, end) arrays (end exclusive)."""
    m = mask.astype(np.int8)
    dm = np.diff(np.pad(m, ((1, 1), (0, 0))), axis=0)
    s_r, s_c = np.nonzero(dm == 1)
    e_r, e_c = np.nonzero(dm == -1)
    order_s = np.lexsort((s_r, s_c))
    order_e = np.lexsort((e_r, e_c))
    return s_c[order_s], s_r[order_s], e_r[order_e]


def _straight_edges(sd: np.ndarray, thr: float, min_len: int, smooth: int = 9, k: int = 3) -> dict:
    """Straight axis-aligned step edges in signed diff sd.

    Gradient = mean of k pixels after minus mean of k pixels before, after
    smoothing along the edge, so edges softened by video codecs still register.
    Returns {'v': [...], 'h': [...]} of dicts pos/sign/a/b, merged across
    neighbouring parallel lines.
    """
    out = {}
    for axis in ("v", "h"):
        if axis == "v":
            sm = cv2.blur(sd, (1, smooth))
        else:
            sm = cv2.blur(sd, (smooth, 1)).T  # work down columns
        n_along, n_pos = sm.shape
        pad = np.pad(sm, ((0, 0), (k + 1, k + 1)), mode="edge")
        c = np.cumsum(pad, axis=1, dtype=np.float64)
        xp = np.arange(n_pos) + k + 1
        right = (c[:, xp + 1 + k] - c[:, xp + 1]) / k
        left = (c[:, xp] - c[:, xp - k]) / k
        g = right - left
        segs = []
        for sign in (1, -1):
            cols, a, b = _runs(g * sign >= thr)
            for col, s0, e0 in zip(cols, a, b):
                if e0 - s0 >= min_len:
                    segs.append({"pos": int(col), "sign": sign, "a": int(s0), "b": int(e0)})
        out[axis] = _merge_parallel(segs)
    return out


def _merge_parallel(segs: list[dict], gap: int = 3) -> list[dict]:
    groups: list[dict] = []
    for s in sorted(segs, key=lambda s: (s["sign"], s["pos"])):
        for gp in groups:
            if gp["sign"] == s["sign"] and s["pos"] - gp["pos_max"] <= gap:
                gp["members"].append(s)
                gp["pos_max"] = s["pos"]
                break
        else:
            groups.append({"sign": s["sign"], "pos_max": s["pos"], "members": [s]})
    merged = []
    for gp in groups:
        m = max(gp["members"], key=lambda s: s["b"] - s["a"])
        merged.append({"pos": m["pos"], "sign": gp["sign"], "a": m["a"], "b": m["b"], "length": m["b"] - m["a"]})
    return merged


def _side_steps(sd: np.ndarray, box, band: int = 4) -> dict:
    """Median signed diff just inside each side minus just outside it."""
    h, w = sd.shape
    x1, y1, x2, y2 = box
    ya, yb = y1 + band, y2 - band
    xa, xb = x1 + band, x2 - band
    steps = {}
    if ya >= yb or xa >= xb:
        return steps
    if x1 - band - 1 >= 0:
        steps["left"] = float(np.median(sd[ya:yb, x1 + 2 : x1 + 2 + band]) - np.median(sd[ya:yb, x1 - 1 - band : x1 - 1]))
    if x2 + band + 2 <= w:
        steps["right"] = float(np.median(sd[ya:yb, x2 - 1 - band : x2 - 1]) - np.median(sd[ya:yb, x2 + 2 : x2 + 2 + band]))
    if y1 - band - 1 >= 0:
        steps["top"] = float(np.median(sd[y1 + 2 : y1 + 2 + band, xa:xb]) - np.median(sd[y1 - 1 - band : y1 - 1, xa:xb]))
    if y2 + band + 2 <= h:
        steps["bottom"] = float(np.median(sd[y2 - 1 - band : y2 - 1, xa:xb]) - np.median(sd[y2 + 2 : y2 + 2 + band, xa:xb]))
    return steps


def detect_box(sd: np.ndarray, thr: float = 0.8, min_len: int = 40, cover: float = 0.75,
               min_step: float = 0.8, tol: int = 10) -> dict | None:
    """Find a rectangle whose sides are straight step edges with one consistent sign."""
    h, w = sd.shape
    edges = _straight_edges(sd, thr, min_len)
    V, Hh = edges["v"], edges["h"]
    best = None
    for L in V:
        for R in V:
            if R["pos"] - L["pos"] < min_len or L["sign"] != -R["sign"]:
                continue
            ov = min(L["b"], R["b"]) - max(L["a"], R["a"])
            if ov < cover * min(L["length"], R["length"]):
                continue
            ya, yb = min(L["a"], R["a"]), max(L["b"], R["b"])
            tops = [T for T in Hh if T["sign"] == L["sign"] and abs(T["pos"] - ya) <= tol]
            bots = [B for B in Hh if B["sign"] == R["sign"] and abs(B["pos"] - yb) <= tol]
            # layer running off the top/bottom of the frame: that side has no edge
            top_opts = tops or ([{"pos": 0, "a": L["pos"], "b": R["pos"], "length": R["pos"] - L["pos"], "border": True}] if ya <= tol else [])
            bot_opts = bots or ([{"pos": h, "a": L["pos"], "b": R["pos"], "length": R["pos"] - L["pos"], "border": True}] if yb >= h - tol else [])
            for T in top_opts:
                for B in bot_opts:
                    if B["pos"] - T["pos"] < min_len:
                        continue
                    if not (T.get("border") and B.get("border")):
                        ovh = min(T["b"], B["b"]) - max(T["a"], B["a"])
                        if ovh < cover * min(T["b"] - T["a"], B["b"] - B["a"]):
                            continue
                        xa, xb = min(T["a"], B["a"]), max(T["b"], B["b"])
                        if abs(L["pos"] - xa) > tol or abs(R["pos"] - xb) > tol:
                            continue
                    box = [int(L["pos"]), int(T["pos"]), int(R["pos"]), int(B["pos"])]
                    steps = _side_steps(sd, box)
                    if len(steps) < 3:
                        continue
                    vals = list(steps.values())
                    if not (all(v >= min_step for v in vals) or all(v <= -min_step for v in vals)):
                        continue
                    score = min(abs(v) for v in vals)
                    if best is None or score > best["min_abs_step"]:
                        best = {
                            "box": box,
                            "steps": {kk: round(v, 2) for kk, v in steps.items()},
                            "min_abs_step": round(score, 2),
                        }
    return best


def check_frame(comp: np.ndarray, plate: np.ndarray, args, thr: float) -> dict:
    if comp.shape != plate.shape:
        return {"ok": False, "reason": f"size mismatch comp {comp.shape[1]}x{comp.shape[0]} vs plate {plate.shape[1]}x{plate.shape[0]}"}
    h, w = plate.shape[:2]
    d = np.abs(comp.astype(np.int16) - plate.astype(np.int16)).max(axis=2).astype(np.float32)
    signed = (comp.astype(np.float32) - plate.astype(np.float32)).mean(axis=2)
    reasons: list[str] = []
    res: dict = {}

    # rectangular box leak (independent of the changed-pixel ROI)
    box = None if args.no_box_check else detect_box(signed, min_len=max(24, int(round(0.03 * max(h, w)))))
    if box is not None:
        ref = float(np.percentile(np.abs(signed), 99.9))
        lvl = box["min_abs_step"]
        box["frame_change_p999"] = round(ref, 2)
        box["leak"] = bool(lvl <= args.box_faint_max or lvl < 0.35 * ref)
        res["rect_box"] = box
        if box["leak"]:
            reasons.append(f"rectangular box {tuple(box['box'])} with consistent step {lvl:.2f} on its sides")

    cb = changed_bbox(d, thr)
    if cb is None:
        res.update(roi=None, note="no composite change on this frame")
        res["ok"] = not reasons
        if reasons:
            res["reasons"] = reasons
        return res
    bx1, by1, bx2, by2 = cb
    roi = expand_box(cb, args.expand, h, w)
    x1, y1, x2, y2 = roi
    clipped = {"left": bx1 == 0, "top": by1 == 0, "right": bx2 == w, "bottom": by2 == h}
    sides = perimeter_sides((h, w), roi, args.band, clipped)
    res.update(
        changed_bbox=[bx1, by1, bx2, by2],
        roi=[x1, y1, x2, y2],
        clipped_sides=[kk for kk, v in clipped.items() if v],
    )
    if not sides:
        res["note"] = "ROI touches every frame border; no perimeter to measure"
        res["ok"] = not reasons
        if reasons:
            res["reasons"] = reasons
        return res
    pm = np.zeros((h, w), bool)
    for m in sides.values():
        pm |= m
    per_max = float(d[pm].max())
    per_mean = float(d[pm].mean())

    lf = cv2.GaussianBlur(signed, (0, 0), 3.0)
    ref_mask = outside_reference((h, w), roi, max(args.expand, 4) + 20)
    ref_level = float(np.median(lf[ref_mask])) if ref_mask.any() else 0.0
    side_steps = {kk: float(np.median(lf[m]) - ref_level) for kk, m in sides.items()}
    step = float(np.median(lf[pm]) - ref_level)
    worst_side = max(side_steps, key=lambda kk: abs(side_steps[kk]))

    outside = np.ones((h, w), bool)
    outside[y1:y2, x1:x2] = False
    out_max = float(d[outside].max()) if outside.any() else 0.0
    noise = float(np.percentile(d[outside], 99.5)) if outside.any() else 0.0

    res.update(
        perimeter_max_diff=round(per_max, 3),
        perimeter_mean_diff=round(per_mean, 3),
        lf_step=round(step, 3),
        lf_step_sides={kk: round(v, 3) for kk, v in side_steps.items()},
        outside_roi_max_diff=round(out_max, 3),
        outside_roi_noise_p995=round(noise, 3),
    )

    if abs(step) > args.max_step:
        reasons.append(f"low-frequency perimeter step {step:+.2f} exceeds {args.max_step}")
    if abs(side_steps[worst_side]) > args.max_step:
        reasons.append(f"{worst_side} side step {side_steps[worst_side]:+.2f} exceeds {args.max_step}")
    if args.allow_codec_noise:
        limit = max(args.max_border, noise + args.codec_margin)
        res["border_limit"] = round(limit, 3)
        if per_max > limit and abs(step) > args.max_step * 0.5:
            reasons.append(f"perimeter max diff {per_max:.1f} above codec-noise limit {limit:.1f} with step {step:+.2f}")
    else:
        if per_max > args.max_border:
            reasons.append(f"perimeter max diff {per_max:.1f} exceeds {args.max_border}")
        if out_max > args.max_border:
            reasons.append(f"outside-ROI max diff {out_max:.1f} exceeds {args.max_border}")
    res["ok"] = not reasons
    if reasons:
        res["reasons"] = reasons
    return res


def diff_tile(comp: np.ndarray, plate: np.ndarray, res: dict, label: str) -> np.ndarray:
    d = np.abs(comp.astype(np.int16) - plate.astype(np.int16)).max(axis=2)
    h, w = d.shape
    roi = res.get("roi")
    if res.get("rect_box", {}) and res["rect_box"].get("leak"):
        roi = res["rect_box"]["box"]
    if roi:
        x1, y1, x2, y2 = roi
        cx1, cy1, cx2, cy2 = max(0, x1 - 60), max(0, y1 - 40), min(w, x2 + 60), min(h, y2 + 40)
    else:
        cx1, cy1, cx2, cy2 = 0, 0, w, h
    tile = cv2.applyColorMap(np.clip(d[cy1:cy2, cx1:cx2] * 10, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    tw = 480
    s = tw / max(1, tile.shape[1])
    tile = cv2.resize(tile, (tw, max(1, int(round(tile.shape[0] * s)))), interpolation=cv2.INTER_NEAREST)
    if roi:
        x1, y1, x2, y2 = roi
        cv2.rectangle(tile, (int((x1 - cx1) * s), int((y1 - cy1) * s)), (int((x2 - cx1) * s) - 1, int((y2 - cy1) * s) - 1), (255, 255, 255), 1)
    txt = f"{label} |comp-plate| x10 {'PASS' if res.get('ok') else 'FAIL'}"
    cv2.putText(tile, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
    cv2.putText(tile, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return tile


def save_sheet(tiles: list[np.ndarray], path: str) -> None:
    cols = min(4, len(tiles))
    hmax = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.zeros((hmax - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cv2.imwrite(path, np.vstack(rows))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp", required=True, help="composited image, video, directory or printf/glob frame sequence")
    ap.add_argument("--plate", required=True, help="original plate image, video, directory or frame sequence (a single image is reused for every frame)")
    ap.add_argument("--frames", help="comma-separated frame indices to check")
    ap.add_argument("--sample", type=int, help="check N evenly spaced frames (default 8)")
    ap.add_argument("--expand", type=int, default=10, help="px to expand the changed-pixel bounding box (default 10)")
    ap.add_argument("--band", type=int, default=2, help="perimeter band width in px (default 2)")
    ap.add_argument("--threshold", type=float, help="changed-pixel threshold on max-channel diff (default 0 lossless, 3 with --allow-codec-noise)")
    ap.add_argument("--max-step", type=float, default=1.5, help="max |low-frequency perimeter step| (default 1.5)")
    ap.add_argument("--max-border", type=float, default=1.0, help="max perimeter / outside-ROI diff for lossless frames (default 1.0)")
    ap.add_argument("--allow-codec-noise", action="store_true", help="encoded video: judge raw diffs against the frame's outside-ROI noise floor")
    ap.add_argument("--codec-margin", type=float, default=4.0, help="allowed perimeter excess over the noise floor with --allow-codec-noise")
    ap.add_argument("--box-faint-max", type=float, default=12.0, help="a rectangular box whose side step is at most this many levels counts as a leak (default 12)")
    ap.add_argument("--no-box-check", action="store_true", help="skip rectangular-box detection (e.g. when a faint rectangular object is intended)")
    ap.add_argument("--diff-sheet", help="save a x10 contrast diff strip PNG with the ROI drawn")
    ap.add_argument("--json", help="write the JSON report here")
    args = ap.parse_args()
    thr = args.threshold if args.threshold is not None else (3.0 if args.allow_codec_noise else 0.0)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            comp = load_source(args.comp, tmp, "comp")
            plate = load_source(args.plate, tmp, "plate")
            nc, npl = len(comp), len(plate)
            n = nc if npl == 1 else min(nc, npl)
            idx = pick_frames(n, args.frames, args.sample)
            results = []
            tiles = []
            for i in idx:
                cf = get_frame(comp, i)
                pf = get_frame(plate, 0 if npl == 1 else i)
                r = check_frame(cf, pf, args, thr)
                r["frame"] = i
                results.append(r)
                if args.diff_sheet:
                    tiles.append(diff_tile(cf, pf, r, f"f{i:04d}"))
            if args.diff_sheet and tiles:
                save_sheet(tiles, args.diff_sheet)
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError) as e:
        print(f"check_matte_leak: {e}", file=sys.stderr)
        return 2

    failing = [r for r in results if not r["ok"]]
    report = {
        "result": "FAIL" if failing else "PASS",
        "mode": "codec-noise" if args.allow_codec_noise else "lossless",
        "threshold": thr,
        "frames_checked": idx,
        "frames": results,
        "failing": [{"frame": r["frame"], "reasons": r.get("reasons", [r.get("reason", "")])} for r in failing],
    }
    for r in results:
        if r.get("roi") is None:
            line = f"  f{r['frame']:04d}: {r.get('note', r.get('reason', ''))}"
        else:
            line = (f"  f{r['frame']:04d}: ROI={tuple(r['roi'])} perimeter max={r.get('perimeter_max_diff')} "
                    f"mean={r.get('perimeter_mean_diff')} lf-step={r.get('lf_step', 0):+.2f} "
                    f"outside max={r.get('outside_roi_max_diff')} noise p99.5={r.get('outside_roi_noise_p995')}")
        if r.get("rect_box"):
            line += f" rect-box={tuple(r['rect_box']['box'])} step={r['rect_box']['min_abs_step']}"
        line += ("  FAIL: " + "; ".join(r.get("reasons", [r.get("reason", "")]))) if not r["ok"] else "  PASS"
        print(line)
    print(f"check_matte_leak: {report['result']} ({len(results) - len(failing)}/{len(results)} frames pass)"
          + (f"; failing frames: {[r['frame'] for r in failing]}" if failing else ""))
    if args.diff_sheet:
        print(f"diff sheet: {args.diff_sheet}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
    return 1 if failing else 0


if __name__ == "__main__":
    raise SystemExit(main())
