#!/usr/bin/env python3
"""Check character locomotion using MediaPipe Pose keypoint tracking + phase-correlation ground tracking:
foot-ground contact, stance-phase foot-to-ground velocity mismatch (foot-slip), and air-running.

    check_locomotion.py --video shots/S05.mp4 --mode run --out work/qa/S05_locomotion
    check_locomotion.py --video shots/S05.mp4 --mode zero_g --out work/qa/S05_zero_g
    check_locomotion.py --video shots/S05.mp4 --mode fly --out work/qa/S05_fly

Modes:
  run / walk    track hip/knee/ankle/foot keypoints every frame, validate horizontal ground-plane surface
                support beneath the feet, and compare planted-foot horizontal velocity (dx_foot) directly
                against ground strip horizontal velocity (dx_ground) via phase correlation + template match.
                Flags AIR_RUNNING (active legs over empty air) and FOOT_SLIP (planted foot moves faster
                backward or slower/forward than the ground beneath it).
  fly / zero_g  validate that an airborne/zero-G character is not pumping legs in a running cycle without a surface.
                Flags AIR_RUNNING_IN_FLIGHT when cyclic alternating knee/ankle pumping occurs while airborne.

Uses MediaPipe Pose Landmarker (models/pose_landmarker_lite.task, Apache-2.0, installed by setup_envs.sh) when
available, falling back to foreground motion-blob tracking on synthetic/non-humanoid clips.
Writes <out>.json, <out>.md, and <out>_locomotion_sheet.png (annotated 2x3 contact sheet with leg skeleton,
foot contact markers, ground-support band, and equal-scale planted-foot vs. ground velocity vectors).
Last stdout line: CHECK_LOCOMOTION PASS|REVIEW|FAIL: ... -> <out>.json. Exit 0 pass, 1 fail, 2 review.
"""
import argparse, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("run", "walk", "fly", "zero_g")

TH = {
    "ground_support_min": 0.18,      # min horizontal ground-plane support score directly beneath feet
    "leg_activity_min": 1.35,        # min hip-relative foot/leg motion (px/step at 480w) for active legs
    "leg_cycle_min": 0.36,           # min cyclic alternating leg-pumping score in fly/zero_g mode
    "stance_y_tol_leg": 0.14,        # max vertical distance above y_ground (fraction of leg length) for stance
    "slip_abs_min_1280": 6.0,        # min |foot_dx - ground_dx| (px/frame at 1280w) to flag FOOT_SLIP
    "speed_ratio_max": 1.35,         # max |foot_dx| / max(|ground_dx|, 0.5) before backward foot-slip
    "speed_ratio_min": 0.70,         # min |foot_dx| / max(|ground_dx|, 0.5) before forward skating
    "slip_fail_frac": 0.35,          # fraction of stance frames slipping to escalate REVIEW -> FAIL
    "slide_ratio_max": 0.55,         # fallback (no-pose) optical-flow slide ratio threshold
    "slide_abs_min": 1.90,           # fallback (no-pose) optical-flow slide abs error (px/step at 480w)
    "slide_floor": 2.50,             # fallback (no-pose) denominator floor
    "min_run_samples": 3,            # consecutive failing samples required to emit a flagged range
    "offscreen_y": 0.97,             # feet below this fraction of height are clipped off-screen
    "fail_frac": 0.30,               # fraction of evaluated frames failing to escalate REVIEW -> FAIL
}

# MediaPipe Pose landmark indices
LM_L_SH, LM_R_SH = 11, 12
LM_L_HIP, LM_R_HIP = 23, 24
LM_L_KNEE, LM_R_KNEE = 25, 26
LM_L_ANK, LM_R_ANK = 27, 28
LM_L_HEEL, LM_R_HEEL = 29, 30
LM_L_TOE, LM_R_TOE = 31, 32

SKELETON_EDGES = [
    (LM_L_SH, LM_R_SH), (LM_L_SH, LM_L_HIP), (LM_R_SH, LM_R_HIP), (LM_L_HIP, LM_R_HIP),
    (LM_L_HIP, LM_L_KNEE), (LM_L_KNEE, LM_L_ANK), (LM_L_ANK, LM_L_HEEL), (LM_L_ANK, LM_L_TOE),
    (LM_R_HIP, LM_R_KNEE), (LM_R_KNEE, LM_R_ANK), (LM_R_ANK, LM_R_HEEL), (LM_R_ANK, LM_R_TOE),
]


def load_pose_landmarker():
    """Load MediaPipe PoseLandmarker from models/pose_landmarker_lite.task if installed."""
    candidates = [
        os.environ.get("ANIME_POSE_MODEL", ""),
        os.path.join(HERE, "..", "models", "pose_landmarker_lite.task"),
        "/workspace/anime-studio/models/pose_landmarker_lite.task",
    ]
    model_path = next((p for p in candidates if p and os.path.isfile(p)), None)
    if not model_path:
        return None, None
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            num_poses=1,
            min_pose_detection_confidence=0.25,
            min_pose_presence_confidence=0.25,
        )
        return mp, vision.PoseLandmarker.create_from_options(opts)
    except Exception:
        return None, None


def estimate_bg_flow(flow):
    h, w = flow.shape[:2]
    b, bw = max(4, h // 8), max(4, w // 8)
    border = np.concatenate([
        flow[:b, :, :].reshape(-1, 2),
        flow[h - b :, :, :].reshape(-1, 2),
        flow[:, :bw, :].reshape(-1, 2),
        flow[:, w - bw :, :].reshape(-1, 2),
    ], axis=0)
    return float(np.median(border[:, 0])), float(np.median(border[:, 1]))


def detect_pose_keypoints(frame_bgr, mp_mod, pose_det, w_out, h_out):
    """Return pose dict scaled to (w_out, h_out) with hips, knees, ankles, feet, or None."""
    if mp_mod is None or pose_det is None:
        return None
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = pose_det.detect(mp_mod.Image(image_format=mp_mod.ImageFormat.SRGB, data=rgb))
    if not res.pose_landmarks:
        return None
    lm = res.pose_landmarks[0]
    pts = {}
    for idx in (LM_L_SH, LM_R_SH, LM_L_HIP, LM_R_HIP, LM_L_KNEE, LM_R_KNEE,
                LM_L_ANK, LM_R_ANK, LM_L_HEEL, LM_R_HEEL, LM_L_TOE, LM_R_TOE):
        p = lm[idx]
        pts[idx] = (float(p.x * w_out), float(p.y * h_out), float(getattr(p, "visibility", 1.0)))

    def foot_pt(ank, heel, toe):
        # Horizontal contact point: midpoint of heel & toe; vertical contact: lowest of ankle/heel/toe
        fx = 0.5 * (pts[heel][0] + pts[toe][0])
        fy = max(pts[ank][1], pts[heel][1], pts[toe][1])
        fv = max(pts[ank][2], pts[heel][2], pts[toe][2])
        return (float(fx), float(fy), float(fv))

    lf = foot_pt(LM_L_ANK, LM_L_HEEL, LM_L_TOE)
    rf = foot_pt(LM_R_ANK, LM_R_HEEL, LM_R_TOE)
    hip_c = (0.5 * (pts[LM_L_HIP][0] + pts[LM_R_HIP][0]), 0.5 * (pts[LM_L_HIP][1] + pts[LM_R_HIP][1]))
    leg_len = max(12.0, max(lf[1], rf[1]) - hip_c[1])

    all_x = [p[0] for p in pts.values()]
    all_y = [p[1] for p in pts.values()]
    pad_x = max(8.0, 0.15 * (max(all_x) - min(all_x)))
    pad_y = max(6.0, 0.08 * (max(all_y) - min(all_y)))
    bbox = (
        int(np.clip(min(all_x) - pad_x, 0, w_out - 2)),
        int(np.clip(min(all_y) - pad_y, 0, h_out - 2)),
        int(np.clip(max(all_x) + pad_x, 2, w_out)),
        int(np.clip(max(all_y) + 2, 4, h_out)),
    )
    return {
        "pts": pts,
        "l_foot": lf,
        "r_foot": rf,
        "hip_c": hip_c,
        "leg_len": float(leg_len),
        "bbox": bbox,
    }


def measure_ground_dx(prev_gray, gray, gy0, gy1):
    """Measure horizontal displacement (px/frame, native res) of the ground strip [gy0:gy1]
    using Hanning-windowed phase correlation + sub-pixel normalized template matching.
    Handles fast scrolling (>50 px/frame) where Farneback optical flow aliases or under-reports.
    """
    H, W = gray.shape
    gy0 = max(0, min(H - 16, int(gy0)))
    gy1 = min(H, max(gy0 + 16, int(gy1)))
    s0 = prev_gray[gy0:gy1, :]
    s1 = gray[gy0:gy1, :]
    if float(np.std(s0)) < 2.5 or float(np.std(s1)) < 2.5:
        return 0.0, 0.0

    hann = cv2.createHanningWindow((W, gy1 - gy0), cv2.CV_32F)
    (dx_pc, _dy_pc), resp_pc = cv2.phaseCorrelate(s0.astype(np.float32), s1.astype(np.float32), hann)

    margin = min(140, W // 6)
    if W - 2 * margin >= 32:
        tmpl = s0[:, margin : W - margin]
        res = cv2.matchTemplate(s1, tmpl, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        dx_tm = float(max_loc[0] - margin)
        x_idx = max_loc[0]
        if 0 < x_idx < res.shape[1] - 1:
            y0, y1, y2 = float(res[0, x_idx - 1]), float(res[0, x_idx]), float(res[0, x_idx + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                dx_tm += 0.5 * (y0 - y2) / denom
    else:
        dx_tm, max_val = dx_pc, 0.0

    if resp_pc >= 0.15 and abs(dx_pc - dx_tm) <= 6.0:
        return float(0.5 * (dx_pc + dx_tm)), float(max(resp_pc, max_val))
    if resp_pc >= 0.22:
        return float(dx_pc), float(resp_pc)
    if max_val >= 0.70:
        return float(dx_tm), float(max_val)
    return float(dx_pc), float(resp_pc)


def track_stance_velocity(video_path, ground_y=None, measure_ground=True):
    """Per-frame native-resolution stance-phase foot tracker (shared with match_ground_speed.py).

    Returns a dict with:
      width, height, fps, total_frames, y_ground, med_leg, ground_strip_y (gy0, gy1),
      dominant_sign, measured_stance_speed_px_per_frame, measured_ground_speed_px_per_frame,
      per_frame: list of dicts for frames 0..N-1 with keys:
        frame, pose, planted_foot ('L'|'R'|'none'), foot_dx_raw, foot_dx, ground_dx, ground_conf,
        slip_px, speed_ratio, in_stance
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mp_mod, pose_det = load_pose_landmarker()
    poses = []
    grays = []
    for _ in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        poses.append(detect_pose_keypoints(frame, mp_mod, pose_det, W, H))
        if measure_ground:
            grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    if pose_det is not None:
        try:
            pose_det.close()
        except Exception:
            pass

    n = len(poses)
    valid_poses = [p for p in poses if p is not None]
    if not valid_poses:
        return {
            "width": W, "height": H, "fps": fps, "total_frames": n,
            "y_ground": float(ground_y * H) if ground_y is not None else float(0.85 * H),
            "med_leg": float(0.30 * H), "ground_strip_y": (int(0.85 * H), min(H - 2, int(0.98 * H))),
            "dominant_sign": -1.0,
            "measured_stance_speed_px_per_frame": 0.0,
            "measured_ground_speed_px_per_frame": 0.0,
            "per_frame": [
                {"frame": i, "pose": None, "planted_foot": "none", "foot_dx_raw": 0.0, "foot_dx": 0.0,
                 "ground_dx": 0.0, "ground_conf": 0.0, "slip_px": 0.0, "speed_ratio": 1.0, "in_stance": False}
                for i in range(n)
            ],
        }

    valid_y = [max(p["l_foot"][1], p["r_foot"][1]) for p in valid_poses]
    y_ground = float(ground_y * H) if ground_y is not None else float(np.percentile(valid_y, 75))
    med_leg = float(np.median([p["leg_len"] for p in valid_poses]))

    gy0 = min(H - 48, max(int(y_ground + 2), int(0.78 * H)))
    gy1 = min(H - 2, gy0 + max(48, int(0.12 * H)))

    # Pass 1: ground dx + candidate stance frames
    tol = TH["stance_y_tol_leg"] * med_leg
    max_step_dx = 0.45 * med_leg
    per_frame = []
    cand_dxs = []
    for i in range(n):
        g_dx, g_conf = (0.0, 0.0)
        if measure_ground and i > 0:
            g_dx, g_conf = measure_ground_dx(grays[i - 1], grays[i], gy0, gy1)

        planted = "none"
        f_dx_raw = 0.0
        if i > 0 and poses[i] is not None and poses[i - 1] is not None:
            p0, p1 = poses[i - 1], poses[i]
            l_near = (y_ground - p1["l_foot"][1]) <= tol and (y_ground - p0["l_foot"][1]) <= tol
            r_near = (y_ground - p1["r_foot"][1]) <= tol and (y_ground - p0["r_foot"][1]) <= tol
            dlx = p1["l_foot"][0] - p0["l_foot"][0]
            drx = p1["r_foot"][0] - p0["r_foot"][0]
            if l_near and r_near:
                planted, f_dx_raw = ("L", dlx) if p1["l_foot"][1] >= p1["r_foot"][1] else ("R", drx)
            elif l_near:
                planted, f_dx_raw = "L", dlx
            elif r_near:
                planted, f_dx_raw = "R", drx
            if planted != "none" and abs(f_dx_raw) >= max_step_dx:
                # Reject single-frame MediaPipe L/R swap spike
                planted, f_dx_raw = "none", 0.0
            if planted != "none":
                cand_dxs.append(f_dx_raw)

        per_frame.append({
            "frame": i,
            "pose": poses[i],
            "planted_foot": planted,
            "foot_dx_raw": float(f_dx_raw),
            "foot_dx": float(f_dx_raw),
            "ground_dx": float(g_dx),
            "ground_conf": float(g_conf),
            "slip_px": 0.0,
            "speed_ratio": 1.0,
            "in_stance": False,
        })

    # Dominant stance direction from median candidate foot_dx
    med_cand = float(np.median(cand_dxs)) if cand_dxs else 0.0
    dom_sign = float(np.sign(med_cand)) if abs(med_cand) >= 1.0 else -1.0

    # Mark confirmed stance frames (moving in dominant stance direction, or stationary if med_cand ~ 0)
    for pf in per_frame:
        if pf["planted_foot"] != "none":
            if abs(med_cand) < 1.5 or (pf["foot_dx_raw"] * dom_sign > 0):
                pf["in_stance"] = True
            else:
                pf["planted_foot"] = "none"

    # Light 3-frame median smoothing of foot_dx across contiguous stance frames to suppress ±2-3 px landmark jitter
    for i in range(n):
        if not per_frame[i]["in_stance"]:
            continue
        vals = [per_frame[i]["foot_dx_raw"]]
        for j in (i - 1, i + 1):
            if 0 <= j < n and per_frame[j]["in_stance"] and per_frame[j]["planted_foot"] == per_frame[i]["planted_foot"]:
                vals.append(per_frame[j]["foot_dx_raw"])
        pf_dx = float(np.median(vals))
        g_dx = per_frame[i]["ground_dx"]
        per_frame[i]["foot_dx"] = pf_dx
        per_frame[i]["slip_px"] = float(pf_dx - g_dx)
        per_frame[i]["speed_ratio"] = float(abs(pf_dx) / max(abs(g_dx), 0.5))

    stance_rows = [pf for pf in per_frame if pf["in_stance"]]
    med_stance = float(np.median([pf["foot_dx"] for pf in stance_rows])) if stance_rows else 0.0
    med_gnd = float(np.median([pf["ground_dx"] for pf in stance_rows])) if stance_rows else (
        float(np.median([pf["ground_dx"] for pf in per_frame[1:]])) if n > 1 else 0.0
    )

    return {
        "width": W,
        "height": H,
        "fps": fps,
        "total_frames": n,
        "y_ground": y_ground,
        "med_leg": med_leg,
        "ground_strip_y": (gy0, gy1),
        "dominant_sign": dom_sign,
        "measured_stance_speed_px_per_frame": med_stance,
        "measured_ground_speed_px_per_frame": med_gnd,
        "per_frame": per_frame,
    }


def fallback_bbox(rel_mag, prev_box, fixed_box, W, H):
    if fixed_box is not None:
        bx, by, bw, bh = fixed_box
        return (
            int(np.clip(bx * W, 0, W - 2)),
            int(np.clip(by * H, 0, H - 2)),
            int(np.clip((bx + bw) * W, 2, W)),
            int(np.clip((by + bh) * H, 4, H)),
        )
    med = float(np.median(rel_mag))
    mad = float(np.median(np.abs(rel_mag - med))) * 1.4826
    thr = max(0.85, med + max(0.9, 1.8 * mad))
    mask = (rel_mag > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cands = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 0.006 * W * H or area > 0.72 * W * H or w < 14 or h < 20:
            continue
        cands.append((float(area), (int(x), int(y), int(x + w), int(y + h))))
    if cands:
        cands.sort(reverse=True)
        return cands[0][1]
    return prev_box or (int(0.25 * W), int(0.20 * H), int(0.75 * W), int(0.85 * H))


def measure_ground_support(frame, flow, foot_x0, foot_x1, foot_y, char_h, ground_y_norm=None):
    """Score (0..1) whether a continuous horizontal ground/ledge surface exists directly beneath the feet."""
    H, W = frame.shape[:2]
    band_top = max(0, int(foot_y - max(4, 0.04 * char_h)))
    band_bot = min(H, int(foot_y + max(16, 0.22 * char_h)))
    span = max(32, int(foot_x1 - foot_x0))
    bx0 = max(0, int(foot_x0 - 0.35 * span))
    bx1 = min(W, int(foot_x1 + 0.35 * span))
    if band_bot - band_top < 6 or bx1 - bx0 < 16:
        return 0.0, (bx0, band_top, bx1, band_bot)

    roi = frame[band_top:band_bot, bx0:bx1]
    rw = roi.shape[1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 50, 135)
    min_len = max(14, int(0.24 * rw))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=max(10, min_len // 2), minLineLength=min_len, maxLineGap=10)
    horiz_span = 0.0
    if lines is not None:
        col_mask = np.zeros(rw, dtype=np.uint8)
        for seg in lines.reshape(-1, 4):
            lx0, ly0, lx1, ly1 = seg
            ang = abs(np.degrees(np.arctan2(ly1 - ly0, lx1 - lx0)))
            if ang <= 18.0 or ang >= 162.0:
                col_mask[min(lx0, lx1) : max(lx0, lx1) + 1] = 1
        horiz_span = float(col_mask.mean())

    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    h_e = float(((np.abs(gy) > 22.0) & (np.abs(gy) > 1.5 * np.abs(gx))).sum())
    v_e = float(((np.abs(gx) > 22.0) & (np.abs(gx) > 1.5 * np.abs(gy))).sum())
    horiz_dom = h_e / (h_e + v_e + 1e-5)

    gf = flow[band_top:band_bot, bx0:bx1]
    if gf.size:
        g_med_x, g_med_y = float(np.median(gf[:, :, 0])), float(np.median(gf[:, :, 1]))
        g_dev = float(np.median(np.hypot(gf[:, :, 0] - g_med_x, gf[:, :, 1] - g_med_y)))
        flow_coh = float(np.clip(1.0 - g_dev / 4.5, 0.25, 1.0))
    else:
        flow_coh = 0.5

    foot_y_norm = foot_y / float(H)
    align = float(np.clip(1.0 - abs(foot_y_norm - ground_y_norm) / 0.12, 0.0, 1.0)) if ground_y_norm is not None else 1.0
    score = (0.65 * horiz_span + 0.35 * horiz_dom * (0.30 + 0.70 * horiz_span)) * flow_coh * align
    return float(np.clip(score, 0.0, 1.0)), (bx0, band_top, bx1, band_bot)


def runs_of(frames, step, min_samples=2):
    out = []
    for f in frames:
        if out and f - out[-1][1] <= max(step * 2, 4):
            out[-1][1] = f
            out[-1][2] += 1
        else:
            out.append([f, f, 1])
    return [(a, b) for a, b, k in out if k >= min_samples]


def draw_arrow(img, origin, vec, color, scale=2.0, label=None):
    ox, oy = int(origin[0]), int(origin[1])
    ex = int(np.clip(ox + vec[0] * scale, 6, img.shape[1] - 6))
    ey = int(np.clip(oy + vec[1] * scale, 6, img.shape[0] - 6))
    cv2.arrowedLine(img, (ox, oy), (ex, ey), color, 2, tipLength=0.28)
    if label:
        cv2.putText(img, label, (ox + 4, max(14, oy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


def build_contact_sheet(video_path, rows, out_png, fps, w_proc, h_proc, mode, native_w, overall='pass'):
    if not rows:
        return
    # Prefer stance frames or failing frames so the 6-tile sheet shows the most informative moments
    fail_rows = [r for r in rows if r["verdict"] not in ("PASS", "OFFSCREEN")]
    stance_rows = [r for r in rows if r.get("planted_foot", "none") != "none"]
    pool = fail_rows if (overall != 'pass' and len(fail_rows) >= 4) else (stance_rows if len(stance_rows) >= 6 else rows)
    idxs = np.linspace(0, len(pool) - 1, min(6, len(pool)), dtype=int)
    chosen = [pool[i] for i in idxs]
    cap = cv2.VideoCapture(video_path)
    tw, th = 426, 240
    sx, sy = tw / float(w_proc), th / float(h_proc)
    # Equal-scale velocity arrow scaling: 1.8 px on tile per 1 px/frame at 1280w (clamped neatly)
    v_scale = 1.6 * (1280.0 / max(320.0, float(native_w)))
    tiles = []
    for r in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, r["frame"])
        ok, frame = cap.read()
        if not ok:
            continue
        tile = cv2.resize(frame, (tw, th))
        pts = r.get("pose_pts")
        if pts:
            for a, b in SKELETON_EDGES:
                pa, pb = pts.get(str(a)), pts.get(str(b))
                if pa and pb:
                    cv2.line(tile, (int(pa[0] * sx), int(pa[1] * sy)), (int(pb[0] * sx), int(pb[1] * sy)), (0, 235, 255), 2, cv2.LINE_AA)
            for key, col in (("l_foot", (255, 110, 255)), ("r_foot", (255, 200, 60))):
                fp = r.get(key)
                if fp:
                    rad = 6 if r.get("planted_foot") == ("L" if key == "l_foot" else "R") else 4
                    cv2.circle(tile, (int(fp[0] * sx), int(fp[1] * sy)), rad, col, -1)
        else:
            x0, y0, x1, y1 = r["bbox"]
            cv2.rectangle(tile, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (0, 235, 255), 2)

        gx0, gy0, gx1, gy1 = r["ground_box"]
        gcol = (0, 225, 80) if r["ground_support"] >= TH["ground_support_min"] else (0, 50, 255)
        cv2.rectangle(tile, (int(gx0 * sx), int(gy0 * sy)), (int(gx1 * sx), int(gy1 * sy)), gcol, 2)

        # Draw planted-foot velocity (magenta) & ground velocity (green) AT THE EXACT SAME SCALE below top header (keeps floor & feet unobstructed)
        ax = tw // 2
        ay_ft = 54
        ay_gnd = 72
        overlay = tile.copy()
        cv2.rectangle(overlay, (6, 42), (tw - 6, 82), (14, 14, 14), -1)
        cv2.addWeighted(overlay, 0.72, tile, 0.28, 0, tile)
        f_dx = float(r.get("foot_dx_px", 0.0))
        g_dx = float(r.get("ground_dx_px", 0.0))
        if r.get("planted_foot", "none") != "none":
            draw_arrow(tile, (ax, ay_ft), (f_dx, 0.0), (255, 80, 255), scale=v_scale, label=f"ft({r['planted_foot']})={f_dx:+.1f}")
        else:
            cv2.putText(tile, "ft=airborne", (12, ay_ft + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA)
        draw_arrow(tile, (ax, ay_gnd), (g_dx, 0.0), (0, 255, 90), scale=v_scale, label=f"gnd={g_dx:+.1f}")

        v = r["verdict"]
        bcol = (0, 165, 0) if v in ("PASS", "OFFSCREEN") else (0, 0, 220)
        cv2.rectangle(tile, (0, 0), (tw, 40), (18, 18, 18), -1)
        cv2.rectangle(tile, (0, 0), (8, 40), bcol, -1)
        tag = "MP" if pts else "FB"
        line1 = f"f{r['frame']} ({r['frame']/fps:.2f}s) [{tag}] {v} | gnd_sup={r['ground_support']:.2f}"
        if r.get("planted_foot", "none") != "none":
            line2 = f"ft={f_dx:+.1f} gnd={g_dx:+.1f} slip={r['slip_px']:+.1f}px ({r['speed_ratio']:.2f}x)"
        else:
            line2 = f"airborne/swing | gnd={g_dx:+.1f} leg={r['leg_activity']:.1f}"
        cv2.putText(tile, line1[:58], (12, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tile, line2[:58], (12, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (215, 235, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()
    if not tiles:
        return
    while len(tiles) % 3 != 0 and len(tiles) > 3:
        tiles.append(np.zeros_like(tiles[0]))
    cols = min(3, len(tiles))
    grid = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    sheet = np.vstack(grid)
    bar = np.full((28, sheet.shape[1], 3), 24, dtype=np.uint8)
    leg = f"check_locomotion [{mode}] | Magenta arrow: planted foot dx  Green arrow: ground dx (SAME SCALE) | Yellow: MediaPipe leg skeleton"
    cv2.putText(bar, leg, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, np.vstack([sheet, bar]))


def analyse_video(video_path, mode, per_second=8, fixed_box=None, ground_y=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Pass A: full-rate native-res stance-phase & ground velocity tracking (when pose tracking enabled)
    stance_info = None
    if fixed_box is None:
        stance_info = track_stance_velocity(video_path, ground_y=ground_y, measure_ground=(mode in ("run", "walk")))

    # Pass B: sampled ground-support + leg-activity + fallback optical flow
    step = 1 if (mode in ("run", "walk") and fixed_box is None) else max(1, int(round(fps / max(1, per_second))))
    w_proc = 480
    h_proc = int(round(w_proc * native_h / max(1, native_w)))
    sx_to_proc = w_proc / float(max(1, native_w))
    sy_to_proc = h_proc / float(max(1, native_h))

    cap = cv2.VideoCapture(video_path)
    prev_gray = None
    prev_box = None
    prev_pose_proc = None
    rows = []

    for f in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        im = cv2.resize(frame, (w_proc, h_proc))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            if stance_info is not None and f < len(stance_info["per_frame"]):
                p0 = stance_info["per_frame"][f]["pose"]
                if p0 is not None:
                    prev_pose_proc = {
                        "l_foot": (p0["l_foot"][0] * sx_to_proc, p0["l_foot"][1] * sy_to_proc, p0["l_foot"][2]),
                        "r_foot": (p0["r_foot"][0] * sx_to_proc, p0["r_foot"][1] * sy_to_proc, p0["r_foot"][2]),
                        "hip_c": (p0["hip_c"][0] * sx_to_proc, p0["hip_c"][1] * sy_to_proc),
                    }
            continue

        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
        bg_vx, bg_vy = estimate_bg_flow(flow)
        rel_vx = flow[:, :, 0] - bg_vx
        rel_vy = flow[:, :, 1] - bg_vy
        rel_mag = np.hypot(rel_vx, rel_vy)

        pf = stance_info["per_frame"][f] if (stance_info is not None and f < len(stance_info["per_frame"])) else None
        pose_nat = pf["pose"] if pf is not None else None

        if pose_nat is not None:
            lf = (pose_nat["l_foot"][0] * sx_to_proc, pose_nat["l_foot"][1] * sy_to_proc, pose_nat["l_foot"][2])
            rf = (pose_nat["r_foot"][0] * sx_to_proc, pose_nat["r_foot"][1] * sy_to_proc, pose_nat["r_foot"][2])
            hip_c = (pose_nat["hip_c"][0] * sx_to_proc, pose_nat["hip_c"][1] * sy_to_proc)
            bx0, by0, bx1, by1 = pose_nat["bbox"]
            bbox = (int(bx0 * sx_to_proc), int(by0 * sy_to_proc), int(bx1 * sx_to_proc), int(by1 * sy_to_proc))
            x0, y0, x1, y1 = bbox
            ch = max(20, y1 - y0)
            foot_x0, foot_x1 = min(lf[0], rf[0]), max(lf[0], rf[0])
            foot_y = max(lf[1], rf[1])
            foot_box = (
                int(max(0, foot_x0 - 12)),
                int(max(0, min(lf[1], rf[1]) - 14)),
                int(min(w_proc, foot_x1 + 12)),
                int(min(h_proc, foot_y + 6)),
            )

            if prev_pose_proc is not None:
                dl_x = (lf[0] - hip_c[0]) - (prev_pose_proc["l_foot"][0] - prev_pose_proc["hip_c"][0])
                dl_y = (lf[1] - hip_c[1]) - (prev_pose_proc["l_foot"][1] - prev_pose_proc["hip_c"][1])
                dr_x = (rf[0] - hip_c[0]) - (prev_pose_proc["r_foot"][0] - prev_pose_proc["hip_c"][0])
                dr_y = (rf[1] - hip_c[1]) - (prev_pose_proc["r_foot"][1] - prev_pose_proc["hip_c"][1])
                # Normalize per-step activity to 3-frame (8Hz) equivalent so thresholds stay consistent across step=1 and step=3
                norm_k = 3.0 / max(1.0, float(step))
                leg_activity = float(0.5 * (np.hypot(dl_x, dl_y) + np.hypot(dr_x, dr_y)) * norm_k)
                lr_diff = float(np.hypot(dl_x - dr_x, dl_y - dr_y) * norm_k)
                leg_vx_med = float((dl_x - dr_x) * norm_k)
            else:
                leg_activity, lr_diff, leg_vx_med = 0.0, 0.0, 0.0

            ground_support, ground_box = measure_ground_support(im, flow, foot_x0, foot_x1, foot_y, ch, ground_y_norm=ground_y)
            planted_foot = pf["planted_foot"] if pf["in_stance"] else "none"
            foot_dx_px = float(pf["foot_dx"])
            ground_dx_px = float(pf["ground_dx"])
            slip_px = float(pf["slip_px"]) if pf["in_stance"] else 0.0
            speed_ratio = float(pf["speed_ratio"]) if pf["in_stance"] else 1.0
            planted_err = abs(slip_px)
            slide_ratio = abs(slip_px) / (abs(ground_dx_px) + 2.5) if pf["in_stance"] else 0.0

            offscreen = (min(lf[1], rf[1]) / float(h_proc) >= TH["offscreen_y"]) or (max(lf[2], rf[2]) < 0.15 and hip_c[1] / float(h_proc) > 0.80)
            pose_pts_ser = {str(k): [round(v[0] * sx_to_proc, 1), round(v[1] * sy_to_proc, 1)] for k, v in pose_nat["pts"].items()}
            l_foot_ser = [round(lf[0], 1), round(lf[1], 1)]
            r_foot_ser = [round(rf[0], 1), round(rf[1], 1)]
            prev_pose_proc = {"l_foot": lf, "r_foot": rf, "hip_c": hip_c}
        else:
            bbox = fallback_bbox(rel_mag, prev_box, fixed_box, w_proc, h_proc)
            x0, y0, x1, y1 = bbox
            ch = max(20, y1 - y0)
            ly0 = y0 + int(0.60 * ch)
            fy0 = y0 + int(0.80 * ch)
            foot_box = (x0, fy0, x1, y1)
            leg_rel = rel_mag[ly0:y1, x0:x1]
            leg_activity = float(np.percentile(leg_rel, 80)) if leg_rel.size else 0.0
            mid_x = (x0 + x1) // 2
            l_seg, r_seg = rel_vx[ly0:y1, x0:mid_x], rel_vx[ly0:y1, mid_x:x1]
            lr_diff = float(abs(np.median(l_seg) - np.median(r_seg))) if (l_seg.size and r_seg.size) else 0.0
            leg_vx_med = float(np.median(rel_vx[ly0:y1, x0:x1])) if leg_rel.size else 0.0
            ground_support, ground_box = measure_ground_support(im, flow, x0, x1, y1, ch, ground_y_norm=ground_y)
            gx0, gy0, gx1, gy1 = ground_box
            g_patch = flow[gy0:gy1, gx0:gx1]
            g_vx = float(np.median(g_patch[:, :, 0])) if g_patch.size else bg_vx
            g_vy = float(np.median(g_patch[:, :, 1])) if g_patch.size else bg_vy
            f_patch = flow[fy0:y1, x0:x1]
            if f_patch.size:
                planted_err = float(np.percentile(np.hypot(f_patch[:, :, 0] - g_vx, f_patch[:, :, 1] - g_vy), 25))
                f_vx = float(np.median(f_patch[:, :, 0]))
            else:
                planted_err, f_vx = 0.0, g_vx
            g_speed = float(np.hypot(g_vx, g_vy))
            slide_ratio = planted_err / (g_speed + TH["slide_floor"])
            planted_foot = "none"
            foot_dx_px = f_vx / max(1e-6, sx_to_proc) / max(1.0, float(step))
            ground_dx_px = g_vx / max(1e-6, sx_to_proc) / max(1.0, float(step))
            slip_px = foot_dx_px - ground_dx_px
            speed_ratio = abs(foot_dx_px) / max(abs(ground_dx_px), 0.5)
            offscreen = (y1 / float(h_proc)) >= TH["offscreen_y"]
            pose_pts_ser, l_foot_ser, r_foot_ser = None, None, None

        prev_box = bbox
        rows.append({
            "frame": int(f),
            "time_s": round(f / fps, 3),
            "pose_detected": pose_nat is not None,
            "pose_pts": pose_pts_ser,
            "l_foot": l_foot_ser,
            "r_foot": r_foot_ser,
            "bbox": list(bbox),
            "foot_box": list(foot_box),
            "ground_box": list(ground_box),
            "ground_support": round(ground_support, 3),
            "leg_activity": round(leg_activity, 3),
            "lr_diff": round(lr_diff, 3),
            "leg_vx_med": round(leg_vx_med, 3),
            "planted_foot": planted_foot,
            "foot_dx_px": round(foot_dx_px, 2),
            "ground_dx_px": round(ground_dx_px, 2),
            "slip_px": round(slip_px, 2),
            "speed_ratio": round(speed_ratio, 3),
            "planted_err": round(planted_err, 3),
            "slide_ratio": round(slide_ratio, 3),
            "offscreen": bool(offscreen),
            "verdict": "PASS",
        })
        prev_gray = gray

    cap.release()

    if len(rows) >= 4:
        vx_series = np.array([r["leg_vx_med"] for r in rows], dtype=np.float32)
        vx_centered = vx_series - np.median(vx_series)
        zc_rate = float(np.sum(np.diff(np.sign(vx_centered)) != 0)) / max(1.0, len(rows) - 1)
    else:
        zc_rate = 0.0

    slip_abs_thr = TH["slip_abs_min_1280"] * (native_w / 1280.0)

    for r in rows:
        cycle_score = float(np.clip(
            0.45 * min(1.0, r["lr_diff"] / 5.0)
            + 0.35 * min(1.0, r["leg_activity"] / 4.5)
            + 0.20 * min(1.0, zc_rate / 0.35),
            0.0, 1.0
        ))
        r["leg_cycle"] = round(cycle_score, 3)

        if r["offscreen"]:
            r["verdict"] = "OFFSCREEN"
            continue

        if mode in ("run", "walk"):
            if r["leg_activity"] >= TH["leg_activity_min"] and r["ground_support"] < TH["ground_support_min"]:
                r["verdict"] = "AIR_RUNNING"
            elif r["pose_detected"] and r["planted_foot"] != "none" and r["ground_support"] >= TH["ground_support_min"]:
                wrong_dir = (r["foot_dx_px"] * r["ground_dx_px"] < -4.0)
                bad_ratio = (r["speed_ratio"] >= TH["speed_ratio_max"]) or (r["speed_ratio"] <= TH["speed_ratio_min"])
                if abs(r["slip_px"]) >= slip_abs_thr and (bad_ratio or wrong_dir):
                    r["verdict"] = "FOOT_SLIP"
                else:
                    r["verdict"] = "PASS"
            elif (
                not r["pose_detected"]
                and r["ground_support"] >= TH["ground_support_min"]
                and r["planted_err"] >= TH["slide_abs_min"]
                and r["slide_ratio"] >= TH["slide_ratio_max"]
            ):
                r["verdict"] = "FOOT_SLIDE"
            else:
                r["verdict"] = "PASS"
        else:  # fly / zero_g
            if (
                r["ground_support"] < TH["ground_support_min"]
                and r["leg_activity"] >= TH["leg_activity_min"]
                and r["leg_cycle"] >= TH["leg_cycle_min"]
            ):
                r["verdict"] = "AIR_RUNNING_IN_FLIGHT"
            else:
                r["verdict"] = "PASS"

    return total, fps, step, w_proc, h_proc, native_w, stance_info, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--video", "--clip", dest="video", required=True)
    ap.add_argument("--mode", choices=MODES, default="run")
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json, <out>.md, <out>_locomotion_sheet.png)")
    ap.add_argument("--per-second", type=int, default=8)
    ap.add_argument("--bbox", default=None, help="optional normalized subject box x,y,w,h (0..1); bypasses PoseLandmarker")
    ap.add_argument("--ground-y", type=float, default=None, help="optional normalized expected ground y (0..1)")
    ap.add_argument("--no-sheet", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="threshold override, e.g. --set ground_support_min=0.25")
    a = ap.parse_args()

    for kv in a.set:
        k, v = kv.split("=", 1)
        TH[k] = float(v)
    fixed_box = tuple(float(x) for x in a.bbox.split(",")) if a.bbox else None

    total, fps, step, w_proc, h_proc, native_w, stance_info, rows = analyse_video(
        a.video, a.mode, per_second=a.per_second, fixed_box=fixed_box, ground_y=a.ground_y
    )

    items = []
    for tag, msg_tpl in (
        ("AIR_RUNNING", "moving legs with no ground surface support under feet (mean gnd={gnd:.2f}, leg={leg:.2f})"),
        ("FOOT_SLIP", "planted foot slips vs ground (med foot_dx={fdx:+.1f} px/f, ground_dx={gdx:+.1f} px/f, slip={slip:+.1f} px/f, ratio={rat:.2f}x)"),
        ("FOOT_SLIDE", "planted foot velocity mismatches ground flow (mean slide_ratio={sld:.2f}, err={err:.2f})"),
        ("AIR_RUNNING_IN_FLIGHT", "cyclic running-leg motion while airborne in {mode} mode (mean cycle={cyc:.2f}, leg={leg:.2f})"),
    ):
        bad_rows = [r for r in rows if r["verdict"] == tag]
        bad_frames = [r["frame"] for r in bad_rows]
        for f0, f1 in runs_of(bad_frames, step, int(TH["min_run_samples"])):
            sub = [r for r in bad_rows if f0 <= r["frame"] <= f1]
            reason = msg_tpl.format(
                gnd=np.mean([r["ground_support"] for r in sub]),
                leg=np.mean([r["leg_activity"] for r in sub]),
                fdx=np.median([r["foot_dx_px"] for r in sub]),
                gdx=np.median([r["ground_dx_px"] for r in sub]),
                slip=np.median([r["slip_px"] for r in sub]),
                rat=np.median([r["speed_ratio"] for r in sub]),
                sld=np.mean([r["slide_ratio"] for r in sub]),
                err=np.mean([r["planted_err"] for r in sub]),
                cyc=np.mean([r["leg_cycle"] for r in sub]),
                mode=a.mode,
            )
            items.append({
                "start_frame": int(f0),
                "end_frame": int(min(total - 1, f1 + step - 1)),
                "time_s": round(f0 / fps, 3),
                "check": tag.lower(),
                "severity": "fail",
                "reason": reason,
            })

    eval_rows = [r for r in rows if r["verdict"] != "OFFSCREEN"]
    stance_eval = [r for r in eval_rows if r["planted_foot"] != "none"]
    slip_count = sum(1 for r in stance_eval if r["verdict"] == "FOOT_SLIP")
    slip_frac = slip_count / max(1, len(stance_eval))
    bad_count = sum(1 for r in eval_rows if r["verdict"] != "PASS")
    bad_frac = bad_count / max(1, len(eval_rows))

    if not items:
        overall = "pass"
    elif bad_frac >= TH["fail_frac"] or (stance_eval and slip_frac >= TH["slip_fail_frac"]):
        overall = "fail"
    else:
        overall = "review"
        for it in items:
            it["severity"] = "review"

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    sheet_path = a.out + "_locomotion_sheet.png"
    if not a.no_sheet:
        build_contact_sheet(a.video, rows, sheet_path, fps, w_proc, h_proc, a.mode, native_w, overall=overall)

    pose_frac = float(np.mean([1.0 if r["pose_detected"] else 0.0 for r in rows])) if rows else 0.0
    med_stance_dx = float(np.median([r["foot_dx_px"] for r in stance_eval])) if stance_eval else 0.0
    med_gnd_dx = float(np.median([r["ground_dx_px"] for r in stance_eval])) if stance_eval else 0.0
    med_slip = float(np.median([r["slip_px"] for r in stance_eval])) if stance_eval else 0.0
    med_abs_slip = float(np.median([abs(r["slip_px"]) for r in stance_eval])) if stance_eval else 0.0
    rec_bg_mult = abs(med_stance_dx) / max(abs(med_gnd_dx), 0.5) if stance_eval else 1.0

    metrics = {
        "sampled_frames": len(rows),
        "evaluated_frames": len(eval_rows),
        "pose_detected_frac": round(pose_frac, 3),
        "offscreen_frames": len(rows) - len(eval_rows),
        "stance_frames": len(stance_eval),
        "foot_slip_frames": slip_count,
        "foot_slip_frac": round(slip_frac, 3),
        "failing_frames": bad_count,
        "failing_frac": round(bad_frac, 3),
        "mean_ground_support": round(float(np.mean([r["ground_support"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_leg_activity": round(float(np.mean([r["leg_activity"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "measured_stance_speed_px_per_frame": round(med_stance_dx, 2),
        "measured_ground_speed_px_per_frame": round(med_gnd_dx, 2),
        "median_slip_px": round(med_slip, 2),
        "median_abs_slip_px": round(med_abs_slip, 2),
        "recommended_bg_speed_multiplier": round(rec_bg_mult, 3),
        "mean_slide_ratio": round(float(np.mean([r["slide_ratio"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "max_leg_cycle": round(float(max([r["leg_cycle"] for r in eval_rows], default=0.0)), 3),
    }

    report = {
        "tool": "check_locomotion",
        "video": a.video,
        "mode": a.mode,
        "fps": fps,
        "total_frames": total,
        "native_width": native_w,
        "overall": overall,
        "thresholds": TH,
        "metrics": metrics,
        "sheet": None if a.no_sheet else sheet_path,
        "items": items,
        "samples": [{k: v for k, v in r.items() if k != "pose_pts"} for r in rows],
    }
    json_path = a.out + ".json"
    md_path = a.out + ".md"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    lines = [
        f"# Locomotion check ({a.mode}): {overall.upper()}",
        f"- Video: `{a.video}` ({total} frames @ {fps:.2f} fps, {native_w}px wide)",
        f"- Pose tracking: {metrics['pose_detected_frac']*100:.0f}% MediaPipe Pose Landmarker ({len(rows)} sampled, {len(eval_rows)} evaluated, {len(stance_eval)} stance frames)",
        f"- Ground support (mean): {metrics['mean_ground_support']:.3f} (min {TH['ground_support_min']})",
        f"- Stance velocity: foot={metrics['measured_stance_speed_px_per_frame']:+.2f} px/f vs ground={metrics['measured_ground_speed_px_per_frame']:+.2f} px/f | med slip={metrics['median_slip_px']:+.2f} px/f | ratio={metrics['recommended_bg_speed_multiplier']:.2f}x | slip frames={slip_count}/{len(stance_eval)} ({slip_frac*100:.0f}%)",
        f"- Leg activity (mean): {metrics['mean_leg_activity']:.2f}, max cycle: {metrics['max_leg_cycle']:.2f}",
    ]
    if not a.no_sheet:
        lines.append(f"- Diagnostic sheet: `{sheet_path}`")
    if items:
        lines.append("\n## Flagged ranges")
        for it in items:
            lines.append(f"- frames {it['start_frame']}-{it['end_frame']} ({it['time_s']:.2f}s) [{it['check']}/{it['severity']}]: {it['reason']}")
    else:
        lines.append("\nNo locomotion defects flagged.")
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"CHECK_LOCOMOTION {overall.upper()}: {len(items)} range(s), gnd={metrics['mean_ground_support']:.2f}, ft={metrics['measured_stance_speed_px_per_frame']:+.1f}, gnd_dx={metrics['measured_ground_speed_px_per_frame']:+.1f}, slip={metrics['median_slip_px']:+.1f}px ({metrics['recommended_bg_speed_multiplier']:.2f}x) -> {json_path}")
    sys.exit(0 if overall == "pass" else (1 if overall == "fail" else 2))


if __name__ == "__main__":
    main()
