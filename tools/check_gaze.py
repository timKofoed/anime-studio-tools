#!/usr/bin/env python3
"""Check character eye-line / gaze contact by compositing a temporary diagnostic guideline from the sharp back
corner of each eye through the pupil center and checking which target face-feature bounding box it intersects.

    check_gaze.py --video shots/S09.mp4 --mode mutual --out work/qa/S09_gaze
    check_gaze.py --video shots/S09.mp4 --mode target --target 0.5,0.4 --out work/qa/S09_target
    check_gaze.py --video shots/S09.mp4 --mode camera --out work/qa/S09_cam
    check_gaze.py --video shots/S09.mp4 --mode mutual --eyes override.json --out work/qa/S09_gaze

Modes:
  mutual  two or more characters expected to hold eye contact with each other; checks whether each sight-line
          intersects the partner's eye_box (PASS), chin_box (LOOKING_AT_CHIN), hair_box (LOOKING_AT_HAIR), or misses (GAZE_MISS).
  target  character(s) looking at a specific normalized point --target x,y (0..1).
  camera  character(s) looking directly into the camera (pupil centered in eye socket).

Uses MediaPipe Face Landmarker (models/face_landmarker.task, Apache-2.0, installed by setup_envs.sh) when frontal
faces are detected, and automatically falls back to a skin-relative sclera + horizontal upper-eyelash back-corner
and iris/pupil detector for 3/4 and side-profile anime faces.
Writes <out>.json, <out>.md, and <out>_gaze_sheet.png (annotated 2x3 contact sheet with eye/hair/chin feature boxes
and back-corner -> pupil sight-lines).
Last stdout line: CHECK_GAZE PASS|REVIEW|FAIL: ... -> <out>.json. Exit 0 pass, 1 fail, 2 review.
"""
import argparse, json, math, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("mutual", "target", "camera")

TH = {
    "eye_band_frac": 0.14,       # +- fraction of target face height around target eye_y for target eye_box
    "hair_band_top": 0.45,       # fraction of face height above face top included in hair_box
    "chin_band_bot": 0.30,       # fraction of face height below face bottom included in chin_box
    "target_tol_frac": 0.08,     # normalized frame distance tolerance for --mode target
    "camera_tol_frac": 0.16,     # max |pupil - socket_center| / eye_w for --mode camera
    "min_run_samples": 2,        # consecutive failing samples required to emit a flagged range
    "fail_frac": 0.35,           # fraction of evaluated frames failing to escalate REVIEW -> FAIL
}


def load_face_landmarker():
    candidates = [
        os.environ.get("ANIME_FACE_LANDMARKER", ""),
        os.path.join(HERE, "..", "models", "face_landmarker.task"),
        "/workspace/anime-studio/models/face_landmarker.task",
    ]
    model_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not model_path:
        return None, None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_faces=4,
            min_face_detection_confidence=0.25,
            min_face_presence_confidence=0.25,
        )
        return mp, vision.FaceLandmarker.create_from_options(opts)
    except Exception:
        return None, None


def load_cascade():
    for p in (
        os.path.join(HERE, "..", "models", "lbpcascade_animeface.xml"),
        os.environ.get("ANIME_FACE_CASCADE", ""),
        "/workspace/anime-studio/models/lbpcascade_animeface.xml",
    ):
        if p and os.path.isfile(p):
            c = cv2.CascadeClassifier(p)
            if not c.empty():
                return c
    return None


def feature_boxes_for_face(face, eye_box, H, W):
    """Build explicit target face-feature bounding boxes: eye_box, hair_box, chin_box."""
    fx, fy, fw, fh = [int(v) for v in face]
    ey_c = eye_box[1] + eye_box[3] * 0.5
    eb_half = max(eye_box[3] * 0.75, TH["eye_band_frac"] * fh)
    eye_y0 = max(0, int(ey_c - eb_half))
    eye_y1 = min(H, int(ey_c + eb_half))
    hair_y0 = max(0, int(fy - TH["hair_band_top"] * fh))
    hair_y1 = max(hair_y0 + 4, eye_y0)
    chin_y0 = min(H - 4, eye_y1)
    chin_y1 = min(H, int(fy + fh + TH["chin_band_bot"] * fh))
    return {
        "eye_box": [fx, eye_y0, fw, max(4, eye_y1 - eye_y0)],
        "hair_box": [fx, hair_y0, fw, max(4, hair_y1 - hair_y0)],
        "chin_box": [fx, chin_y0, fw, max(4, chin_y1 - chin_y0)],
    }


def detect_mp_faces(im, mp_mod, face_det, mode):
    """Use MediaPipe FaceLandmarker when frontal/near-frontal faces are present."""
    if mp_mod is None or face_det is None:
        return []
    H, W = im.shape[:2]
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    res = face_det.detect(mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        return []
    chars = []
    for flm in res.face_landmarks:
        xs = [p.x * W for p in flm]
        ys = [p.y * H for p in flm]
        fx, fy = int(max(0, min(xs))), int(max(0, min(ys)))
        fw, fh = int(min(W - fx, max(xs) - fx)), int(min(H - fy, max(ys) - fy))
        if fw < 20 or fh < 20 or len(flm) < 474:
            continue
        # Right eye corners (33 outer, 133 inner) + iris 468; Left eye corners (362 inner, 263 outer) + iris 473
        cx = fx + fw * 0.5
        facing = (1 if cx < W * 0.5 else -1) if mode == "mutual" else 0
        if facing > 0:
            # Facing right: back corner is outer corner (33 or 263 whichever is more left), pupil is iris
            bx, by = flm[33].x * W, flm[33].y * H
            px, py = flm[468].x * W, flm[468].y * H
            ew = max(12, int(abs(flm[133].x - flm[33].x) * W))
        elif facing < 0:
            bx, by = flm[263].x * W, flm[263].y * H
            px, py = flm[473].x * W, flm[473].y * H
            ew = max(12, int(abs(flm[263].x - flm[362].x) * W))
        else:
            # Frontal: average both eyes' socket center -> iris
            bx = 0.25 * (flm[33].x + flm[133].x + flm[362].x + flm[263].x) * W
            by = 0.25 * (flm[33].y + flm[133].y + flm[362].y + flm[263].y) * H
            px = 0.5 * (flm[468].x + flm[473].x) * W
            py = 0.5 * (flm[468].y + flm[473].y) * H
            ew = max(14, int(abs(flm[133].x - flm[33].x) * W))
        eh = max(10, int(0.6 * ew))
        ebox = [int(px - ew * 0.5), int(py - eh * 0.5), ew, eh]
        face = [fx, fy, fw, fh]
        chars.append({
            "name": "",
            "source": "mediapipe",
            "face": face,
            "facing": facing,
            "features": feature_boxes_for_face(face, ebox, H, W),
            "eye": {"score": 1.0, "eye_box": ebox, "base": [round(bx, 1), round(by, 1)], "pupil": [round(px, 1), round(py, 1)]},
        })
    chars.sort(key=lambda c: c["face"][0])
    for idx, c in enumerate(chars):
        c["name"] = ("L" if idx == 0 else "R") if (mode == "mutual" and len(chars) == 2) else f"C{idx+1}"
        if mode == "mutual" and len(chars) == 2:
            c["facing"] = 1 if idx == 0 else -1
    return chars


def find_anime_eye(bgr, face_box, facing_hint, skin_mask, prev_eye_norm=None):
    """Locate the sharp back eye corner and pupil center on an anime/human face.

    Anchors on the dark horizontal upper-eyelash bar in the upper face band
    (0.10..0.48 of head height) paired with the underlying iris/sclera, which
    prevents drift onto nose highlights or nostrils even for dark/crimson eyes.
    """
    H, W = bgr.shape[:2]
    fx, fy, fw, fh = face_box
    ey0 = max(0, int(fy + fh * 0.10))
    ey1 = min(H, int(fy + fh * 0.48))
    if facing_hint > 0:
        ex0 = max(0, int(fx + fw * 0.34))
        ex1 = min(W, int(fx + fw * 0.94))
    elif facing_hint < 0:
        ex0 = max(0, int(fx + fw * 0.06))
        ex1 = min(W, int(fx + fw * 0.66))
    else:
        ex0 = max(0, int(fx + fw * 0.15))
        ex1 = min(W, int(fx + fw * 0.85))
    if ey1 - ey0 < 10 or ex1 - ex0 < 12:
        return None
    roi = bgr[ey0:ey1, ex0:ex1]
    rh, rw = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
    skin = (skin_mask[ey0:ey1, ex0:ex1] > 0)
    skin_vals = gray[skin]
    skin_med = float(np.median(skin_vals)) if skin_vals.size > 20 else float(np.percentile(gray, 60))

    # Eyelash / eye-socket detector: dark horizontal stroke directly above iris/sclera
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    horiz_edge = np.clip(sobel_y - 0.35 * sobel_x, 0, None)
    dark_stroke = np.clip((skin_med - gray) / max(skin_med, 30.0), 0, 1.0)
    lash_map = dark_stroke * (0.4 + 0.6 * (horiz_edge / (np.percentile(horiz_edge, 95) + 1e-6)))
    k_w = max(5, int(rw * 0.16) | 1)
    lash_smooth = cv2.boxFilter(lash_map, -1, (k_w, 3))

    # Eyeball signal just below eyelash: sclera brightness OR iris color saturation
    sclera_sig = np.clip((gray - (skin_med - 10.0)) / 35.0, 0, 1.5) * (hsv[:, :, 1] < 95).astype(np.float32)
    iris_sat = np.clip((hsv[:, :, 1] - 45.0) / 110.0, 0, 1.2) * (gray < skin_med + 20).astype(np.float32)
    eyeball_sig = np.maximum(sclera_sig, iris_sat)

    shift_y = max(2, int(rh * 0.08))
    lash_shifted = np.zeros_like(lash_smooth)
    lash_shifted[shift_y:, :] = lash_smooth[:-shift_y, :]

    skin_dil = cv2.dilate(skin.astype(np.uint8), np.ones((max(9, int(rh * 0.25)), max(9, int(rw * 0.20))), np.uint8)) > 0
    score = (lash_shifted * 1.8 + 0.5) * (eyeball_sig * 1.4 + dark_stroke * 0.6) * skin_dil.astype(np.float32)

    yy = np.linspace(0, 1, rh)[:, None]
    v_prior = np.exp(-((yy - 0.48) / 0.38) ** 2)
    xx = np.linspace(0, 1, rw)[None, :]
    if facing_hint > 0:
        h_prior = 0.55 + 0.45 * xx
    elif facing_hint < 0:
        h_prior = 1.0 - 0.45 * xx
    else:
        h_prior = 1.0 - 0.25 * np.abs(xx - 0.5)
    score = score * v_prior * h_prior

    if prev_eye_norm is not None:
        px_r = (prev_eye_norm[0] * W - ex0) / max(rw, 1)
        py_r = (prev_eye_norm[1] * H - ey0) / max(rh, 1)
        if -0.1 <= px_r <= 1.1 and -0.1 <= py_r <= 1.1:
            dist2 = (xx - px_r) ** 2 + (yy - py_r) ** 2
            score = score * (0.45 + 0.55 * np.exp(-dist2 / (2 * 0.22 ** 2)))

    score_blur = cv2.GaussianBlur(score, (7, 5), 0)
    peak_val = float(score_blur.max())
    if peak_val < 1e-4:
        return None
    py_i, px_i = np.unravel_index(int(np.argmax(score_blur)), score_blur.shape)

    win_w = max(14, int(fw * 0.24))
    win_h = max(8, int(fh * 0.11))
    wx0, wx1 = max(0, px_i - win_w // 2), min(rw, px_i + win_w // 2)
    wy0, wy1 = max(0, py_i - win_h // 2), min(rh, py_i + win_h // 2)
    win_g = gray[wy0:wy1, wx0:wx1]
    win_h_ch = hsv[wy0:wy1, wx0:wx1]
    if win_g.size < 20:
        return None

    wh, ww = win_g.shape
    ir_y0 = max(1, int(wh * 0.20))
    ir_g = win_g[ir_y0:, :]
    ir_sat = win_h_ch[ir_y0:, :, 1]
    pupil_score = (255.0 - ir_g) / 255.0 + 0.65 * (ir_sat / 255.0)
    px_xx = np.linspace(0, 1, ww)[None, :]
    if facing_hint > 0:
        pupil_score *= (0.75 + 0.25 * px_xx)
    elif facing_hint < 0:
        pupil_score *= (1.0 - 0.25 * px_xx)
    iy_l, ix_l = np.unravel_index(int(np.argmax(pupil_score)), pupil_score.shape)
    # 3x3 sub-pixel centroid around peak to avoid +/-1px lever-arm ray jitter
    sy0, sy1 = max(0, iy_l - 1), min(pupil_score.shape[0], iy_l + 2)
    sx0, sx1 = max(0, ix_l - 1), min(pupil_score.shape[1], ix_l + 2)
    patch = np.maximum(pupil_score[sy0:sy1, sx0:sx1], 0.0)
    psum = float(patch.sum())
    if psum > 1e-6:
        py_grid, px_grid = np.mgrid[sy0:sy1, sx0:sx1]
        sub_y = float((patch * py_grid).sum() / psum)
        sub_x = float((patch * px_grid).sum() / psum)
    else:
        sub_y, sub_x = float(iy_l), float(ix_l)
    pupil_x = float(ex0 + wx0 + sub_x)
    pupil_y = float(ey0 + wy0 + ir_y0 + sub_y)

    eye_dark = (win_g < skin_med * 0.78) | (win_h_ch[:, :, 1] > 55)
    ys_e, xs_e = np.where(eye_dark)
    if xs_e.size >= 4:
        if facing_hint >= 0:
            corner_lx = float(np.percentile(xs_e, 10))
            near = ys_e[xs_e <= corner_lx + max(2, ww * 0.18)]
        else:
            corner_lx = float(np.percentile(xs_e, 90))
            near = ys_e[xs_e >= corner_lx - max(2, ww * 0.18)]
        corner_ly = float(0.5 * (np.percentile(near, 20) + np.percentile(near, 85))) if near.size else float(ir_y0 + iy_l)
        corner_x = float(ex0 + wx0 + corner_lx)
        corner_y = float(ey0 + wy0 + corner_ly)
    else:
        dx = -max(8.0, fw * 0.08) if facing_hint >= 0 else max(8.0, fw * 0.08)
        corner_x, corner_y = pupil_x + dx, pupil_y

    min_sep = max(6.0, fw * 0.055)
    if facing_hint > 0 and (pupil_x - corner_x) < min_sep:
        corner_x = pupil_x - min_sep
    elif facing_hint < 0 and (corner_x - pupil_x) < min_sep:
        corner_x = pupil_x + min_sep

    dx_cp = abs(pupil_x - corner_x)
    max_dy = dx_cp * 0.65
    if abs(pupil_y - corner_y) > max_dy:
        corner_y = pupil_y - float(np.sign(pupil_y - corner_y)) * max_dy

    eb_x0, eb_y0 = ex0 + wx0, ey0 + wy0
    eb_w, eb_h = max(12, wx1 - wx0), max(8, wy1 - wy0)
    return {
        "base": [corner_x, corner_y],
        "pupil": [pupil_x, pupil_y],
        "eye_box": [eb_x0, eb_y0, eb_w, eb_h],
        "score": peak_val,
    }

def detect_faces(im, mp_mod, face_det, casc, mode, prev_eyes=None):
    """Detect faces: MediaPipe FaceLandmarker first; fallback to anime cascade + skin-blob profile detector."""
    H, W = im.shape[:2]
    mp_chars = detect_mp_faces(im, mp_mod, face_det, mode)
    need = 2 if mode == "mutual" else 1
    if len(mp_chars) >= need:
        return mp_chars[:2]

    raw_boxes = []
    if casc is not None:
        g = cv2.equalizeHist(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        for (x, y, w, h) in casc.detectMultiScale(g, 1.08, 3, minSize=(36, 36)):
            raw_boxes.append((int(x), int(y), int(w), int(h)))

    ycrcb = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    Ss, Vv = hsv[:, :, 1], hsv[:, :, 2]
    skin = ((Y > 100) & (Vv <= 232) & (Cr >= 133) & (Cr <= 175) & (Cb >= 94) & (Cb <= 138) & (Ss <= 125)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    num, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 0.004 * W * H or area > 0.25 * W * H:
            continue
        if y + h * 0.5 > 0.80 * H or (y < int(0.02 * H) and h < 0.35 * H):
            continue
        ar = w / float(h)
        if ar < 0.35 or ar > 1.65:
            continue
        pad = max(12, int(0.28 * w))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        dark_frac = float((cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 55).mean())
        if dark_frac < 0.16:
            continue
        raw_boxes.append((int(x), int(y), int(w), int(h)))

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

    scored = []
    for b in dedup:
        cx = b[0] + b[2] * 0.5
        f_hint = (1 if cx < W * 0.5 else -1) if mode == "mutual" else 0
        key = "L" if f_hint > 0 else ("R" if f_hint < 0 else "C1")
        eye = find_anime_eye(im, b, f_hint, skin, prev_eye_norm=(prev_eyes or {}).get(key))
        if eye is None:
            continue
        scored.append((eye["score"] * math.sqrt(b[2] * b[3]), b, f_hint, eye))

    scored.sort(key=lambda t: t[0], reverse=True)
    if mode == "mutual":
        chosen = []
        for item in scored:
            b = item[1]
            bcx = b[0] + b[2] * 0.5
            if all(abs(bcx - (c[1][0] + c[1][2] * 0.5)) > 0.14 * W for c in chosen):
                chosen.append(item)
            if len(chosen) == 2:
                break
        chosen.sort(key=lambda t: t[1][0])
        chars = []
        for idx, (_, b, _, _) in enumerate(chosen):
            facing = 1 if idx == 0 else -1
            nm = "L" if idx == 0 else "R"
            eye = find_anime_eye(im, b, facing, skin, prev_eye_norm=(prev_eyes or {}).get(nm))
            if eye is not None:
                chars.append({
                    "name": nm,
                    "source": "anime_profile",
                    "face": list(b),
                    "facing": facing,
                    "features": feature_boxes_for_face(b, eye["eye_box"], H, W),
                    "eye": eye,
                })
        return chars

    chars = []
    for idx, (_, b, f_hint, eye) in enumerate(scored[:2]):
        chars.append({
            "name": f"C{idx+1}",
            "source": "anime_profile",
            "face": list(b),
            "facing": f_hint,
            "features": feature_boxes_for_face(b, eye["eye_box"], H, W),
            "eye": eye,
        })
    return chars


def evaluate_mutual(chars):
    """Evaluate back-corner -> pupil sight-lines against target character's eye_box / hair_box / chin_box."""
    if len(chars) < 2:
        return []
    results = []
    for src, dst in [(chars[0], chars[1]), (chars[1], chars[0])]:
        bx, by = src["eye"]["base"]
        px, py = src["eye"]["pupil"]
        dx, dy = px - bx, py - by
        norm = math.hypot(dx, dy) + 1e-6
        ux, uy = dx / norm, dy / norm

        tx, ty = dst["eye"]["pupil"]
        fh = max(1.0, float(dst["face"][3]))
        feats = dst["features"]
        eb, hb, cb = feats["eye_box"], feats["hair_box"], feats["chin_box"]

        if (tx - bx) * ux <= 0:
            results.append({"from": src["name"], "to": dst["name"], "verdict": "GAZE_MISS", "hit": None, "offset_px": None, "offset_face": None, "angle_deg": 180.0})
            continue

        t = (tx - bx) / (ux if abs(ux) > 1e-5 else 1e-5)
        hit_x, hit_y = bx + t * ux, by + t * uy
        offset_px = hit_y - ty
        offset_face = offset_px / fh

        ix, iy = tx - bx, ty - by
        cos_a = max(-1.0, min(1.0, (ux * ix + uy * iy) / (math.hypot(ix, iy) + 1e-6)))
        angle_deg = math.degrees(math.acos(cos_a))

        if (eb[1] <= hit_y <= eb[1] + eb[3]) or angle_deg <= 9.0:
            verdict = "PASS"
        elif cb[1] <= hit_y <= cb[1] + cb[3]:
            verdict = "LOOKING_AT_CHIN"
        elif hb[1] <= hit_y <= hb[1] + hb[3]:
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
            "from": src["name"], "to": "target", "verdict": verdict, "hit": hit,
            "offset_px": round(float(dist), 1), "offset_face": round(float(dist / max(1.0, src["face"][3])), 3),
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
        results.append({
            "from": src["name"], "to": "camera", "verdict": "PASS" if frac <= TH["camera_tol_frac"] else "GAZE_MISS",
            "hit": [round(px, 1), round(py, 1)], "offset_px": round(float(dist), 1), "offset_face": round(float(frac), 3), "angle_deg": 0.0,
        })
    return results


def draw_gaze_overlay(im, chars, evals, mode, target_px=None):
    vis = im.copy()
    H, W = vis.shape[:2]
    for ch in chars:
        feats = ch["features"]
        eb, hb, cb = feats["eye_box"], feats["hair_box"], feats["chin_box"]
        # Eye target box (translucent green)
        ov = vis.copy()
        cv2.rectangle(ov, (eb[0], eb[1]), (eb[0] + eb[2], eb[1] + eb[3]), (0, 220, 80), -1)
        cv2.addWeighted(ov, 0.22, vis, 0.78, 0, vis)
        cv2.rectangle(vis, (eb[0], eb[1]), (eb[0] + eb[2], eb[1] + eb[3]), (0, 240, 90), 2)
        # Hair box (orange outline) & Chin box (magenta outline)
        cv2.rectangle(vis, (hb[0], hb[1]), (hb[0] + hb[2], hb[1] + hb[3]), (0, 165, 255), 1)
        cv2.rectangle(vis, (cb[0], cb[1]), (cb[0] + cb[2], cb[1] + cb[3]), (255, 80, 220), 1)
        # Detected eye socket box (bright cyan)
        ex, ey, ew, eh = ch["eye"]["eye_box"]
        cv2.rectangle(vis, (ex, ey), (ex + ew, ey + eh), (255, 255, 0), 1)

    if target_px is not None:
        cv2.drawMarker(vis, (int(target_px[0]), int(target_px[1])), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)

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
            ex = int(np.clip(hx + ux * 30, 0, W - 1))
            ey = int(np.clip(hy + uy * 30, 0, H - 1))
            cv2.line(vis, (int(bx), int(by)), (ex, ey), col, 2, cv2.LINE_AA)
            cv2.circle(vis, (int(np.clip(hx, 0, W - 1)), int(np.clip(hy, 0, H - 1))), 8, col, 2, cv2.LINE_AA)
            cv2.drawMarker(vis, (int(np.clip(hx, 0, W - 1)), int(np.clip(hy, 0, H - 1))), col, cv2.MARKER_TILTED_CROSS, 12, 2)
        else:
            cv2.line(vis, (int(bx), int(by)), (int(np.clip(bx + ux * 380, 0, W - 1)), int(np.clip(by + uy * 380, 0, H - 1))), col, 2, cv2.LINE_AA)

        cv2.circle(vis, (int(bx), int(by)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(vis, (int(px), int(py)), 4, (255, 255, 0), -1, cv2.LINE_AA)
    return vis


def build_contact_sheet(video_path, rows, out_png, fps, mode, target_px=None, is_image=False):
    if not rows:
        return
    if is_image:
        im = cv2.imread(video_path)
        vis = draw_gaze_overlay(im, rows[0]["characters"], rows[0]["evals"], mode, target_px=target_px)
        cv2.imwrite(out_png, vis)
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
        cv2.putText(tile, " | ".join(parts)[:88], (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    if not tiles:
        return
    while len(tiles) % 3 != 0 and len(tiles) > 3:
        tiles.append(np.zeros_like(tiles[0]))
    cols = min(3, len(tiles))
    sheet = np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)])
    bar = np.full((32, sheet.shape[1], 3), 24, dtype=np.uint8)
    leg = f"check_gaze [{mode}] | White dot: back eye corner  Cyan dot: pupil  Boxes: Green=eye_box  Orange=hair_box  Magenta=chin_box  Line: green=PASS red/orange=MISS"
    cv2.putText(bar, leg, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1, cv2.LINE_AA)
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
        ebox = [int(min(base[0], pupil[0]) - 8), int(min(base[1], pupil[1]) - 6), 22, 16]
        out.append({
            "name": c.get("name", f"C{idx+1}"),
            "source": "override",
            "face": face,
            "facing": int(c.get("facing", 1 if idx == 0 else -1)),
            "features": feature_boxes_for_face(face, ebox, H, W),
            "eye": {"score": 1.0, "eye_box": ebox, "base": [round(float(base[0]), 1), round(float(base[1]), 1)], "pupil": [round(float(pupil[0]), 1), round(float(pupil[1]), 1)]},
        })
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--video", "--clip", "--image", dest="video", required=True, help="video (.mp4) or still image (.png/.jpg)")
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
    is_image = os.path.splitext(a.video)[1].lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    mp_mod, face_det = load_face_landmarker()
    casc = load_cascade()

    frames_to_check = []
    if is_image:
        im = cv2.imread(a.video)
        if im is None:
            sys.exit(f"cannot open image: {a.video}")
        H, W = im.shape[:2]
        total, fps, step = 1, 24.0, 1
        frames_to_check.append((0, im))
    else:
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            sys.exit(f"cannot open video: {a.video}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        step = max(1, int(round(fps / max(1, a.per_second))))
        for f in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if ok:
                frames_to_check.append((f, im))
        cap.release()

    target_px = None
    if a.target:
        tx, ty = [float(v) for v in a.target.split(",")]
        target_px = (tx * W if tx <= 1.01 else tx, ty * H if ty <= 1.01 else ty)

    rows = []
    prev_eyes = {}
    for f, im in frames_to_check:
        chars = load_override_chars(override_data, f, W, H) if override_data else detect_faces(im, mp_mod, face_det, casc, a.mode, prev_eyes=prev_eyes)
        for ch in chars:
            fx, fy, fw, fh = ch["face"]
            px, py = ch["eye"]["pupil"]
            if fw > 0 and fh > 0:
                prev_eyes[ch["name"]] = ((px - fx) / float(fw), (py - fy) / float(fh))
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
            verdict = [e["verdict"] for e in evals if e["verdict"] != "PASS"][0]
        rows.append({"frame": int(f), "time_s": round(f / fps, 3), "verdict": verdict, "characters": chars, "evals": evals})

    if face_det is not None:
        try:
            face_det.close()
        except Exception:
            pass

    min_run = 1 if is_image else int(TH["min_run_samples"])
    items = []
    for tag in ("LOOKING_AT_CHIN", "LOOKING_AT_HAIR", "GAZE_MISS"):
        bad_rows = [r for r in rows if any(e["verdict"] == tag for e in r["evals"])]
        bad_frames = [r["frame"] for r in bad_rows]
        for f0, f1 in runs_of(bad_frames, step, min_run):
            sub_ev = [e for r in bad_rows if f0 <= r["frame"] <= f1 for e in r["evals"] if e["verdict"] == tag]
            who = sorted({f"{e['from']}->{e['to']}" for e in sub_ev})
            mean_ang = float(np.mean([e["angle_deg"] for e in sub_ev if e.get("angle_deg") is not None] or [0.0]))
            mean_off = float(np.mean([e["offset_face"] for e in sub_ev if e.get("offset_face") is not None] or [0.0]))
            items.append({
                "start_frame": int(f0), "end_frame": int(min(total - 1, f1 + step - 1)), "time_s": round(f0 / fps, 3),
                "check": tag.lower(), "severity": "fail",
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
        build_contact_sheet(a.video, rows, sheet_path, fps, a.mode, target_px=target_px, is_image=is_image)

    metrics = {"sampled_frames": len(rows), "evaluated_frames": len(eval_rows), "failing_frames": bad_count, "failing_frac": round(bad_frac, 3)}
    report = {"overall": overall, "mode": a.mode, "video": a.video, "frames": total, "fps": round(fps, 3),
              "thresholds": TH, "metrics": metrics, "items": items, "sheet": None if a.no_sheet else sheet_path, "per_frame": rows}
    with open(a.out + ".json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=1, default=float)

    md = [f"# check_gaze ({a.mode}): {overall.upper()}", f"`{a.video}` ({total} frames @ {fps:.2f} fps) | failing {bad_count}/{len(eval_rows)} evaluated samples ({bad_frac:.0%})", "", f"## Flagged ranges ({len(items)})"]
    md += [f"- frames {it['start_frame']}-{it['end_frame']} ({it['time_s']:.2f} s) `{it['check']}`: {it['reason']}" for it in items] if items else ["- none"]
    if not a.no_sheet:
        md += ["", f"Diagnostic sheet: `{sheet_path}`"]
    with open(a.out + ".md", "w", encoding="utf-8") as fp:
        fp.write("\n".join(md) + "\n")

    print(f"CHECK_GAZE {overall.upper()}: {len(items)} range(s) ({bad_count}/{len(eval_rows)} samples) -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]


if __name__ == "__main__":
    sys.exit(main())
