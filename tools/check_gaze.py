#!/usr/bin/env python3
"""Check character eye-line / gaze contact by compositing a temporary guideline from each eye base through the pupil.

    check_gaze.py --video shots/S09.mp4 --mode mutual --out work/qa/S09_gaze
    check_gaze.py --video shots/S09.mp4 --mode target --target 0.5,0.4 --out work/qa/S09_target
    check_gaze.py --video shots/S09.mp4 --mode camera --out work/qa/S09_cam
    check_gaze.py --video shots/S09.mp4 --mode mutual --eyes override.json --out work/qa/S09_gaze

Modes:
  mutual  two or more characters expected to hold eye contact with each other; flags LOOKING_AT_CHIN,
          LOOKING_AT_HAIR, or GAZE_MISS when a guideline misses the partner's eye-band.
  target  character(s) looking at a specific normalized point --target x,y (0..1).
  camera  character(s) looking directly into the camera (pupil centered in eye socket).

Writes <out>.json, <out>.md, and <out>_gaze_sheet.png (annotated 2x3 contact sheet with eye-base -> pupil
guidelines, target eye-band / hair / chin zones, and per-character verdicts).
Last stdout line: CHECK_GAZE PASS|REVIEW|FAIL: ... -> <out>.json. Exit 0 pass, 1 fail, 2 review.
"""
import argparse, json, math, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("mutual", "target", "camera")

TH = {
    "eye_band_frac": 0.14,       # +- fraction of target face height around target eye_y that counts as eye contact
    "hair_band_top": 0.45,       # fraction of face height above face top still classified as LOOKING_AT_HAIR
    "chin_band_bot": 0.30,       # fraction of face height below face bottom still classified as LOOKING_AT_CHIN
    "target_tol_frac": 0.08,     # normalized frame distance tolerance for --mode target
    "camera_tol_frac": 0.16,     # max |pupil - socket_center| / eye_w for --mode camera
    "min_run_samples": 2,        # consecutive failing samples required to emit a flagged range
    "fail_frac": 0.35,           # fraction of evaluated frames failing to escalate REVIEW -> FAIL
}


def load_cascade():
    for p in (
        os.path.join(HERE, "..", "models", "lbpcascade_animeface.xml"),
        os.environ.get("ANIME_FACE_CASCADE", ""),
    ):
        if p and os.path.isfile(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty():
                return c
    return None


def find_eye_in_face(im, box, facing):
    """Locate eye socket, eye base (sclera/socket center), and pupil center inside a face box."""
    H, W = im.shape[:2]
    x, y, w, h = [int(v) for v in box]
    ey0 = max(0, y + int(0.16 * h))
    ey1 = min(H, y + int(0.58 * h))
    if facing > 0:
        ex0 = max(0, x + int(0.36 * w))
        ex1 = min(W, x + int(0.98 * w))
    elif facing < 0:
        ex0 = max(0, x + int(0.02 * w))
        ex1 = min(W, x + int(0.64 * w))
    else:
        ex0 = max(0, x + int(0.15 * w))
        ex1 = min(W, x + int(0.85 * w))
    roi = im[ey0:ey1, ex0:ex1]
    if roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 8:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(np.float32)
    V = hsv[:, :, 2].astype(np.float32)

    # Sclera: bright, low-saturation pixels inside the eye opening
    sclera = np.clip((V - 140.0) / 80.0, 0.0, 1.0) * np.clip((90.0 - S) / 70.0, 0.0, 1.0)
    # Iris/pupil: either dark core or saturated colored anime iris (violet, crimson, blue, gold, etc.)
    iris_dark = np.clip((115.0 - V) / 90.0, 0.0, 1.0)
    iris_color = np.clip((S - 72.0) / 95.0, 0.0, 1.0) * np.clip((215.0 - V) / 110.0, 0.0, 1.0)
    iris = np.maximum(iris_dark, iris_color * 1.15)

    ew = max(12, int(0.24 * w))
    eh = max(8, int(0.16 * h))
    ew = min(ew, max(4, roi.shape[1] - 2))
    eh = min(eh, max(4, roi.shape[0] - 2))
    k_box = np.ones((eh, ew), np.float32) / float(ew * eh)
    sc_m = cv2.filter2D(sclera, -1, k_box)
    ir_m = cv2.filter2D(iris, -1, k_box)
    comb = np.sqrt(np.maximum(0.0, sc_m) * np.maximum(0.0, ir_m))
    if comb.shape[0] > 4 and comb.shape[1] > 4:
        comb[:2, :] = 0
        comb[-2:, :] = 0
        comb[:, :2] = 0
        comb[:, -2:] = 0
    _, maxv, _, maxl = cv2.minMaxLoc(comb)
    if maxv < 0.045:
        return None

    cx, cy = maxl
    px0 = max(0, cx - ew // 2 - 3)
    px1 = min(roi.shape[1], cx + ew // 2 + 3)
    py0 = max(0, cy - eh // 2 - 2)
    py1 = min(roi.shape[0], cy + eh // 2 + 2)
    ep_sc = sclera[py0:py1, px0:px1]
    ep_ir = iris[py0:py1, px0:px1]
    ep_col = iris_color[py0:py1, px0:px1]
    ph, pw = ep_sc.shape
    if ph < 4 or pw < 4:
        return None

    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    # Exclude upper eyelash arch (top 22%) and bottom border (bottom 8%)
    opening = ((yy >= 0.22 * ph) & (yy <= 0.92 * ph)).astype(np.float32)

    # 1. Sclera centroid = base of the eye socket
    s_w = (ep_sc ** 2) * opening
    if s_w.sum() < 1e-3:
        s_w = ep_sc + 1e-6
    sc_lx = float((xx * s_w).sum() / s_w.sum())
    sc_ly = float((yy * s_w).sum() / s_w.sum())

    # 2. Iris/pupil centroid: prefer colored iris if present, else dark pupil;
    #    for profile faces, restrict to the facing side of the sclera so outer eyelash/hair doesn't pull it backward!
    if float((ep_col * opening).max()) > 0.25:
        p_raw = (ep_col * 1.4 + ep_ir * 0.4) * opening
    else:
        p_raw = ep_ir * opening

    if facing > 0:
        side = np.clip((xx - (sc_lx - 2.0)) / max(3.0, pw * 0.25), 0.15, 1.0)
        # Exclude far-right edge (nose bridge/hair)
        side *= (xx <= 0.92 * pw).astype(np.float32)
    elif facing < 0:
        side = np.clip(((sc_lx + 2.0) - xx) / max(3.0, pw * 0.25), 0.15, 1.0)
        # Exclude far-left edge (nose bridge/hair)
        side *= (xx >= 0.08 * pw).astype(np.float32)
    else:
        side = np.ones_like(xx)

    p_w = (p_raw ** 2) * side
    if p_w.sum() < 1e-3:
        p_w = (ep_ir ** 2) * opening + 1e-6
    pu_lx = float((xx * p_w).sum() / p_w.sum())
    pu_ly = float((yy * p_w).sum() / p_w.sum())

    base_x = ex0 + px0 + sc_lx
    base_y = ey0 + py0 + sc_ly
    pupil_x = ex0 + px0 + pu_lx
    pupil_y = ey0 + py0 + pu_ly

    # In profile, ensure the gaze vector points forward along the character's facing direction
    if facing != 0:
        min_dx = max(6.5, 0.36 * pw)
        if facing > 0 and (pupil_x - base_x) < min_dx:
            base_x = pupil_x - min_dx
        elif facing < 0 and (base_x - pupil_x) < min_dx:
            base_x = pupil_x + min_dx

    return {
        "score": round(float(maxv), 3),
        "eye_box": [int(ex0 + px0), int(ey0 + py0), int(pw), int(ph)],
        "base": [round(float(base_x), 1), round(float(base_y), 1)],
        "pupil": [round(float(pupil_x), 1), round(float(pupil_y), 1)],
    }


def detect_faces(im, casc, mode):
    """Detect anime faces (combining frontal cascade + skin-blob profile detector) and rank by eye confidence."""
    H, W = im.shape[:2]
    raw_boxes = []

    if casc is not None:
        g = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        for (x, y, w, h) in casc.detectMultiScale(g, 1.08, 3, minSize=(36, 36)):
            raw_boxes.append((int(x), int(y), int(w), int(h)))

    # Anime skin-region detector (handles 3/4 and side-profile close-ups where frontal cascade misses)
    ycrcb = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    Ss = hsv[:, :, 1]
    Vv = hsv[:, :, 2]
    skin = ((Y > 100) & (Vv <= 232) & (Cr >= 133) & (Cr <= 175) & (Cb >= 94) & (Cb <= 138) & (Ss <= 125)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    num, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 0.004 * W * H or area > 0.25 * W * H:
            continue
        if y + h * 0.5 > 0.80 * H or y < int(0.02 * H) and h < 0.35 * H:
            continue
        ar = w / float(h)
        if ar < 0.35 or ar > 1.65:
            continue
        # Reject bright glowing background objects (e.g. moon/sun): faces are framed by dark hair/outlines
        pad = max(12, int(0.28 * w))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        dark_frac = float((cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 55).mean())
        if dark_frac < 0.16:
            continue
        raw_boxes.append((int(x), int(y), int(w), int(h)))

    # Deduplicate overlapping boxes (IoU > 0.35)
    raw_boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    dedup = []
    for b in raw_boxes:
        bx0, by0, bw, bh = b
        keep = True
        for k in dedup:
            kx0, ky0, kw, kh = k
            ix0, iy0 = max(bx0, kx0), max(by0, ky0)
            ix1, iy1 = min(bx0 + bw, kx0 + kw), min(by0 + bh, ky0 + kh)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = bw * bh + kw * kh - inter + 1e-6
            if inter / union > 0.35:
                keep = False
                break
        if keep:
            dedup.append(b)

    # Score each candidate by eye-presence confidence
    scored = []
    for b in dedup:
        cx = b[0] + b[2] * 0.5
        # Tentative facing for mutual mode (left half -> +1, right half -> -1)
        f_hint = (1 if cx < W * 0.5 else -1) if mode == "mutual" else 0
        eye = find_eye_in_face(im, b, f_hint)
        if eye is None:
            continue
        scored.append((eye["score"] * math.sqrt(b[2] * b[3]), b, f_hint, eye))

    scored.sort(key=lambda t: t[0], reverse=True)

    if mode == "mutual":
        # Pick top-2 horizontally separated faces (left char facing right, right char facing left)
        chosen = []
        for item in scored:
            b = item[1]
            bcx = b[0] + b[2] * 0.5
            if all(abs(bcx - (c[1][0] + c[1][2] * 0.5)) > 0.14 * W for c in chosen):
                chosen.append(item)
            if len(chosen) == 2:
                break
        chosen.sort(key=lambda t: t[1][0])  # left to right
        chars = []
        for idx, (_, b, _, _) in enumerate(chosen):
            facing = 1 if idx == 0 else -1
            eye = find_eye_in_face(im, b, facing)
            if eye is not None:
                chars.append({
                    "name": "L" if idx == 0 else "R",
                    "face": list(b),
                    "facing": facing,
                    "eye": eye,
                })
        return chars

    # target / camera: return up to 2 strongest faces
    chars = []
    for idx, (_, b, f_hint, eye) in enumerate(scored[:2]):
        chars.append({"name": f"C{idx+1}", "face": list(b), "facing": f_hint, "eye": eye})
    return chars


def evaluate_mutual(chars):
    """Evaluate eye-contact guidelines between two characters."""
    if len(chars) < 2:
        return []
    results = []
    pairs = [(chars[0], chars[1]), (chars[1], chars[0])]
    for src, dst in pairs:
        bx, by = src["eye"]["base"]
        px, py = src["eye"]["pupil"]
        dx, dy = px - bx, py - by
        norm = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / norm, dy / norm

        tx, ty = dst["eye"]["pupil"]
        fx, fy, fw, fh = dst["face"]
        eye_band_half = TH["eye_band_frac"] * fh

        # Check ray goes toward partner
        if (tx - bx) * ux <= 0:
            results.append({
                "from": src["name"],
                "to": dst["name"],
                "verdict": "GAZE_MISS",
                "hit": None,
                "offset_px": None,
                "offset_face": None,
                "angle_deg": 180.0,
            })
            continue

        t = (tx - bx) / (ux if abs(ux) > 1e-5 else 1e-5)
        hit_x = bx + t * ux
        hit_y = by + t * uy
        offset_px = hit_y - ty
        offset_face = offset_px / max(1.0, float(fh))

        # Angle between gaze vector and ideal vector from src base -> dst eye
        ix, iy = tx - bx, ty - by
        inorm = math.hypot(ix, iy) + 1e-6
        cos_a = max(-1.0, min(1.0, (ux * ix + uy * iy) / inorm))
        angle_deg = math.degrees(math.acos(cos_a))

        if abs(offset_px) <= eye_band_half:
            verdict = "PASS"
        elif offset_px > eye_band_half and hit_y <= (fy + fh + TH["chin_band_bot"] * fh):
            verdict = "LOOKING_AT_CHIN"
        elif offset_px < -eye_band_half and hit_y >= (fy - TH["hair_band_top"] * fh):
            verdict = "LOOKING_AT_HAIR"
        else:
            verdict = "GAZE_MISS"

        results.append({
            "from": src["name"],
            "to": dst["name"],
            "verdict": verdict,
            "hit": [round(float(hit_x), 1), round(float(hit_y), 1)],
            "offset_px": round(float(offset_px), 1),
            "offset_face": round(float(offset_face), 3),
            "angle_deg": round(float(angle_deg), 1),
        })
    return results


def evaluate_target(chars, target_px, W, H):
    tx, ty = target_px
    tol = TH["target_tol_frac"] * math.hypot(W, H)
    results = []
    for src in chars:
        bx, by = src["eye"]["base"]
        px, py = src["eye"]["pupil"]
        dx, dy = px - bx, py - by
        norm = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / norm, dy / norm
        # Closest point on forward ray to target
        proj = (tx - bx) * ux + (ty - by) * uy
        if proj <= 0:
            verdict, dist, hit = "GAZE_MISS", math.hypot(tx - bx, ty - by), None
        else:
            hx, hy = bx + proj * ux, by + proj * uy
            dist = math.hypot(tx - hx, ty - hy)
            verdict = "PASS" if dist <= tol else "GAZE_MISS"
            hit = [round(hx, 1), round(hy, 1)]
        ix, iy = tx - bx, ty - by
        cos_a = max(-1.0, min(1.0, (ux * ix + uy * iy) / (math.hypot(ix, iy) + 1e-6)))
        results.append({
            "from": src["name"],
            "to": "target",
            "verdict": verdict,
            "hit": hit,
            "offset_px": round(float(dist), 1),
            "offset_face": round(float(dist / max(1.0, src["face"][3])), 3),
            "angle_deg": round(float(math.degrees(math.acos(cos_a))), 1),
        })
    return results


def evaluate_camera(chars):
    results = []
    for src in chars:
        bx, by = src["eye"]["base"]
        px, py = src["eye"]["pupil"]
        ew = max(4.0, float(src["eye"]["eye_box"][2]))
        dist = math.hypot(px - bx, py - by)
        frac = dist / ew
        verdict = "PASS" if frac <= TH["camera_tol_frac"] else "GAZE_MISS"
        results.append({
            "from": src["name"],
            "to": "camera",
            "verdict": verdict,
            "hit": [round(px, 1), round(py, 1)],
            "offset_px": round(float(dist), 1),
            "offset_face": round(float(frac), 3),
            "angle_deg": 0.0,
        })
    return results


def draw_gaze_overlay(im, chars, evals, mode, target_px=None):
    vis = im.copy()
    H, W = vis.shape[:2]

    # 1. Draw target zones (eye-band, hair, chin) on each face
    for ch in chars:
        fx, fy, fw, fh = ch["face"]
        ey = ch["eye"]["pupil"][1]
        eb = int(TH["eye_band_frac"] * fh)
        # Eye-band (translucent green)
        ov = vis.copy()
        cv2.rectangle(ov, (fx, max(0, int(ey - eb))), (fx + fw, min(H, int(ey + eb))), (0, 220, 80), -1)
        cv2.addWeighted(ov, 0.22, vis, 0.78, 0, vis)
        cv2.rectangle(vis, (fx, max(0, int(ey - eb))), (fx + fw, min(H, int(ey + eb))), (0, 230, 90), 1)
        # Hair zone bracket (orange)
        cv2.line(vis, (fx, max(0, int(fy - 0.15 * fh))), (fx + fw, max(0, int(fy - 0.15 * fh))), (0, 175, 255), 1)
        # Chin zone bracket (magenta)
        cv2.line(vis, (fx, min(H - 1, int(fy + fh))), (fx + fw, min(H - 1, int(fy + fh))), (255, 80, 220), 1)

    if target_px is not None:
        tx, ty = int(target_px[0]), int(target_px[1])
        cv2.drawMarker(vis, (tx, ty), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)

    # 2. Draw guidelines from eye base through pupil
    char_map = {c["name"]: c for c in chars}
    for ev in evals:
        src = char_map.get(ev["from"])
        if not src:
            continue
        bx, by = src["eye"]["base"]
        px, py = src["eye"]["pupil"]
        dx, dy = px - bx, py - by
        norm = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / norm, dy / norm
        col = (0, 245, 90) if ev["verdict"] == "PASS" else ((0, 165, 255) if ev["verdict"] == "LOOKING_AT_HAIR" else (40, 50, 255))

        if ev["hit"] is not None:
            hx, hy = ev["hit"]
            # Extend slightly past hit point for visual clarity
            ex = int(np.clip(hx + ux * 35, 0, W - 1))
            ey = int(np.clip(hy + uy * 35, 0, H - 1))
            cv2.line(vis, (int(bx), int(by)), (ex, ey), col, 2, cv2.LINE_AA)
            cv2.circle(vis, (int(np.clip(hx, 0, W - 1)), int(np.clip(hy, 0, H - 1))), 8, col, 2, cv2.LINE_AA)
            cv2.drawMarker(vis, (int(np.clip(hx, 0, W - 1)), int(np.clip(hy, 0, H - 1))), col, cv2.MARKER_TILTED_CROSS, 12, 2)
        else:
            ex = int(np.clip(bx + ux * 400, 0, W - 1))
            ey = int(np.clip(by + uy * 400, 0, H - 1))
            cv2.line(vis, (int(bx), int(by)), (ex, ey), col, 2, cv2.LINE_AA)

        # Eye base (white dot) & pupil (cyan dot)
        cv2.circle(vis, (int(bx), int(by)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(px), int(py)), 4, (255, 255, 0), -1, cv2.LINE_AA)
    return vis


def build_contact_sheet(video_path, rows, out_png, fps, mode, target_px=None):
    if not rows:
        return
    idxs = np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)
    chosen = [rows[int(i)] for i in idxs]
    cap = cv2.VideoCapture(video_path)
    tiles = []
    tw, th = 640, 360
    for r in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame"]))
        ok, im = cap.read()
        if not ok:
            continue
        vis = draw_gaze_overlay(im, r["characters"], r["evals"], mode, target_px=target_px)
        tile = cv2.resize(vis, (tw, th))
        v = r["verdict"]
        bcol = (0, 165, 0) if v == "PASS" else ((0, 140, 220) if v == "NO_FACES" else (0, 0, 220))
        cv2.rectangle(tile, (0, 0), (tw, 30), (18, 18, 18), -1)
        cv2.rectangle(tile, (0, 0), (10, 30), bcol, -1)
        parts = [f"f{r['frame']} ({r['frame']/fps:.2f}s) {v}"]
        for ev in r["evals"]:
            ang = f"{ev['angle_deg']:.1f}d" if ev.get("angle_deg") is not None else ""
            parts.append(f"{ev['from']}->{ev['to']}:{ev['verdict']}({ang})")
        txt = " | ".join(parts)
        cv2.putText(tile, txt[:88], (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    if not tiles:
        return
    while len(tiles) % 3 != 0 and len(tiles) > 3:
        tiles.append(np.zeros_like(tiles[0]))
    cols = min(3, len(tiles))
    grid = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(grid)
    bar = np.full((32, sheet.shape[1], 3), 24, dtype=np.uint8)
    leg = f"check_gaze [{mode}] | White dot: eye base  Cyan dot: pupil  Green band: eye target  Orange: hair  Magenta: chin  Line: green=PASS red/orange=MISS"
    cv2.putText(bar, leg, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, np.vstack([sheet, bar]))


def runs_of(frames, step, min_samples=2):
    out = []
    for f in frames:
        if out and f - out[-1][1] <= step * 2:
            out[-1][1] = f
            out[-1][2] += 1
        else:
            out.append([f, f, 1])
    return [(a, b) for a, b, k in out if k >= min_samples]


def load_override_chars(override_data, frame_idx, W, H):
    """Support optional explicit eye/pupil JSON override (pixel or normalized 0..1 coords)."""
    frames = override_data.get("frames") or {}
    spec = frames.get(str(frame_idx)) or override_data.get("characters")
    if not spec:
        return None
    out = []
    for idx, c in enumerate(spec):
        face = list(c["face"])
        base = list(c["base"])
        pupil = list(c["pupil"])
        if max(face) <= 1.01:
            face = [int(face[0] * W), int(face[1] * H), int(face[2] * W), int(face[3] * H)]
        if max(base) <= 1.01:
            base = [base[0] * W, base[1] * H]
        if max(pupil) <= 1.01:
            pupil = [pupil[0] * W, pupil[1] * H]
        out.append({
            "name": c.get("name", f"C{idx+1}"),
            "face": face,
            "facing": int(c.get("facing", 1 if idx == 0 else -1)),
            "eye": {
                "score": 1.0,
                "eye_box": [int(min(base[0], pupil[0]) - 8), int(min(base[1], pupil[1]) - 6), 20, 14],
                "base": [round(float(base[0]), 1), round(float(base[1]), 1)],
                "pupil": [round(float(pupil[0]), 1), round(float(pupil[1]), 1)],
            },
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--video", "--clip", dest="video", required=True)
    ap.add_argument("--mode", choices=MODES, default="mutual")
    ap.add_argument("--target", default=None, help="normalized x,y target point for --mode target (e.g. 0.5,0.4)")
    ap.add_argument("--eyes", default=None, help="optional JSON file overriding face/eye-base/pupil coordinates")
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json, <out>.md, <out>_gaze_sheet.png)")
    ap.add_argument("--per-second", type=int, default=2)
    ap.add_argument("--no-sheet", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="threshold override, e.g. --set eye_band_frac=0.16")
    a = ap.parse_args()

    for kv in a.set:
        k, v = kv.split("=", 1)
        TH[k] = float(v)
    if a.mode == "target" and not a.target:
        ap.error("--target x,y is required for --mode target")

    override_data = json.load(open(a.eyes)) if a.eyes else None
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {a.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, int(round(fps / max(1, a.per_second))))
    target_px = None
    if a.target:
        tx, ty = [float(v) for v in a.target.split(",")]
        target_px = (tx * W if tx <= 1.01 else tx, ty * H if ty <= 1.01 else ty)

    casc = load_cascade()
    rows = []
    for f in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, im = cap.read()
        if not ok:
            continue
        chars = load_override_chars(override_data, f, W, H) if override_data else detect_faces(im, casc, a.mode)
        if a.mode == "mutual":
            evals = evaluate_mutual(chars) if len(chars) >= 2 else []
        elif a.mode == "target":
            evals = evaluate_target(chars, target_px, W, H) if chars else []
        else:
            evals = evaluate_camera(chars) if chars else []

        if not evals:
            verdict = "NO_FACES"
        elif all(e["verdict"] == "PASS" for e in evals):
            verdict = "PASS"
        else:
            bad_vs = [e["verdict"] for e in evals if e["verdict"] != "PASS"]
            verdict = bad_vs[0]

        rows.append({
            "frame": int(f),
            "time_s": round(f / fps, 3),
            "verdict": verdict,
            "characters": chars,
            "evals": evals,
        })
    cap.release()

    items = []
    for tag in ("LOOKING_AT_CHIN", "LOOKING_AT_HAIR", "GAZE_MISS"):
        bad_rows = [r for r in rows if any(e["verdict"] == tag for e in r["evals"])]
        bad_frames = [r["frame"] for r in bad_rows]
        for f0, f1 in runs_of(bad_frames, step, int(TH["min_run_samples"])):
            sub_ev = [e for r in bad_rows if f0 <= r["frame"] <= f1 for e in r["evals"] if e["verdict"] == tag]
            who = sorted({f"{e['from']}->{e['to']}" for e in sub_ev})
            mean_ang = float(np.mean([e["angle_deg"] for e in sub_ev if e.get("angle_deg") is not None] or [0.0]))
            mean_off = float(np.mean([e["offset_face"] for e in sub_ev if e.get("offset_face") is not None] or [0.0]))
            items.append({
                "start_frame": int(f0),
                "end_frame": int(min(total - 1, f1 + step - 1)),
                "time_s": round(f0 / fps, 3),
                "check": tag.lower(),
                "severity": "fail",
                "reason": f"{', '.join(who)} {tag} (mean offset {mean_off:+.2f} face-h, angle {mean_ang:.1f} deg)",
            })

    eval_rows = [r for r in rows if r["verdict"] != "NO_FACES"]
    bad_count = sum(1 for r in eval_rows if r["verdict"] != "PASS")
    bad_frac = bad_count / max(1, len(eval_rows))
    if not eval_rows:
        overall = "review"
        items.append({"start_frame": 0, "end_frame": max(0, total - 1), "time_s": 0.0, "check": "no_faces", "severity": "review",
                      "reason": "no eyes/faces detected automatically; inspect sheet or pass --eyes override JSON"})
    elif not items:
        overall = "pass"
    elif bad_frac >= TH["fail_frac"]:
        overall = "fail"
    else:
        overall = "review"
        for it in items:
            it["severity"] = "review"

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    sheet_path = a.out + "_gaze_sheet.png"
    if not a.no_sheet:
        build_contact_sheet(a.video, rows, sheet_path, fps, a.mode, target_px=target_px)

    metrics = {
        "sampled_frames": len(rows),
        "evaluated_frames": len(eval_rows),
        "failing_frames": bad_count,
        "failing_frac": round(bad_frac, 3),
    }
    report = {
        "overall": overall,
        "mode": a.mode,
        "video": a.video,
        "frames": total,
        "fps": round(fps, 3),
        "thresholds": TH,
        "metrics": metrics,
        "items": items,
        "sheet": None if a.no_sheet else sheet_path,
        "per_frame": rows,
    }
    with open(a.out + ".json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=1, default=float)

    md = [
        f"# check_gaze ({a.mode}): {overall.upper()}",
        f"`{a.video}` ({total} frames @ {fps:.2f} fps) | failing {bad_count}/{len(eval_rows)} evaluated samples ({bad_frac:.0%})",
        "",
        f"## Flagged ranges ({len(items)})",
    ]
    if items:
        for it in items:
            md.append(f"- frames {it['start_frame']}-{it['end_frame']} ({it['time_s']:.2f} s) `{it['check']}`: {it['reason']}")
    else:
        md.append("- none")
    if not a.no_sheet:
        md += ["", f"Diagnostic sheet: `{sheet_path}`"]
    with open(a.out + ".md", "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    print(f"CHECK_GAZE {overall.upper()}: {len(items)} range(s) ({bad_count}/{len(eval_rows)} samples) -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]


if __name__ == "__main__":
    sys.exit(main())
