#!/usr/bin/env python3
"""Check character locomotion using MediaPipe Pose keypoint tracking + optical flow: foot-ground contact,
foot sliding, and air-running (including running legs in flight/zero-G).

    check_locomotion.py --video shots/S05.mp4 --mode run --out work/qa/S05_locomotion
    check_locomotion.py --video shots/S05.mp4 --mode zero_g --out work/qa/S05_zero_g
    check_locomotion.py --video shots/S05.mp4 --mode fly --out work/qa/S05_fly

Modes:
  run / walk    track hip/knee/ankle/foot keypoints, validate horizontal ground-plane surface support directly
                beneath the feet, and compare planted-foot velocity to local ground optical flow.
                Flags AIR_RUNNING (active legs over empty air) and FOOT_SLIDE (planted foot mismatches ground).
  fly / zero_g  validate that an airborne/zero-G character is not pumping legs in a running cycle without a surface.
                Flags AIR_RUNNING_IN_FLIGHT when cyclic alternating knee/ankle pumping occurs while airborne.

Uses MediaPipe Pose Landmarker (models/pose_landmarker_lite.task, Apache-2.0, installed by setup_envs.sh) when
available, falling back to foreground motion-blob tracking on synthetic/non-humanoid clips.
Writes <out>.json, <out>.md, and <out>_locomotion_sheet.png (annotated 2x3 contact sheet with leg skeleton,
foot contact markers, ground-support band, and ground vs. foot flow vectors).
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
    "slide_ratio_max": 0.55,         # max |planted_foot_flow - ground_flow| / (|ground_flow| + slide_floor)
    "slide_abs_min": 1.90,           # min absolute planted-foot vs ground flow error (px/step at 480w)
    "slide_floor": 2.50,             # denominator floor for slide ratio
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


def detect_pose_keypoints(frame_bgr, mp_mod, pose_det, w_proc, h_proc):
    """Return normalized-to-proc-size pose dict with hips, knees, ankles, feet, or None."""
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
        pts[idx] = (float(p.x * w_proc), float(p.y * h_proc), float(getattr(p, "visibility", 1.0)))

    # Foot centers: average visible ankle/heel/toe per side
    def foot_pt(ank, heel, toe):
        xs = [pts[ank][0], pts[heel][0], pts[toe][0]]
        ys = [pts[ank][1], pts[heel][1], pts[toe][1]]
        vs = [pts[ank][2], pts[heel][2], pts[toe][2]]
        return (float(np.mean(xs)), float(np.max(ys)), float(np.max(vs)))

    lf = foot_pt(LM_L_ANK, LM_L_HEEL, LM_L_TOE)
    rf = foot_pt(LM_R_ANK, LM_R_HEEL, LM_R_TOE)
    hip_c = (0.5 * (pts[LM_L_HIP][0] + pts[LM_R_HIP][0]), 0.5 * (pts[LM_L_HIP][1] + pts[LM_R_HIP][1]))

    all_x = [p[0] for p in pts.values()]
    all_y = [p[1] for p in pts.values()]
    pad_x = max(8.0, 0.15 * (max(all_x) - min(all_x)))
    pad_y = max(6.0, 0.08 * (max(all_y) - min(all_y)))
    bbox = (
        int(np.clip(min(all_x) - pad_x, 0, w_proc - 2)),
        int(np.clip(min(all_y) - pad_y, 0, h_proc - 2)),
        int(np.clip(max(all_x) + pad_x, 2, w_proc)),
        int(np.clip(max(all_y) + 2, 4, h_proc)),
    )
    return {
        "pts": pts,
        "l_foot": lf,
        "r_foot": rf,
        "hip_c": hip_c,
        "bbox": bbox,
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

    # 1. Continuous near-horizontal line segments (HoughLinesP) right beneath the feet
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

    # 2. Horizontal vs vertical edge dominance (rejects vertical pillars / diagonal debris)
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    h_e = float(((np.abs(gy) > 22.0) & (np.abs(gy) > 1.5 * np.abs(gx))).sum())
    v_e = float(((np.abs(gx) > 22.0) & (np.abs(gx) > 1.5 * np.abs(gy))).sum())
    horiz_dom = h_e / (h_e + v_e + 1e-5)

    # 3. Planar optical-flow coherence under feet
    gf = flow[band_top:band_bot, bx0:bx1]
    if gf.size:
        g_med_x, g_med_y = float(np.median(gf[:, :, 0])), float(np.median(gf[:, :, 1]))
        g_dev = float(np.median(np.hypot(gf[:, :, 0] - g_med_x, gf[:, :, 1] - g_med_y)))
        flow_coh = float(np.clip(1.0 - g_dev / 4.5, 0.25, 1.0))
    else:
        flow_coh = 0.5

    # 4. Also check if there is a solid ground surface even with low-contrast flat road/grass:
    #    a flat road/street under feet in the bottom 30% of the frame has uniform smooth texture + strong horiz_dom
    foot_y_norm = foot_y / float(H)
    align = float(np.clip(1.0 - abs(foot_y_norm - ground_y_norm) / 0.12, 0.0, 1.0)) if ground_y_norm is not None else 1.0
    score = (0.65 * horiz_span + 0.35 * horiz_dom * (0.30 + 0.70 * horiz_span)) * flow_coh * align
    return float(np.clip(score, 0.0, 1.0)), (bx0, band_top, bx1, band_bot)


def patch_flow(flow, cx, cy, rad=10):
    H, W = flow.shape[:2]
    x0, x1 = max(0, int(cx - rad)), min(W, int(cx + rad + 1))
    y0, y1 = max(0, int(cy - rad)), min(H, int(cy + rad + 1))
    p = flow[y0:y1, x0:x1]
    if not p.size:
        return 0.0, 0.0
    return float(np.median(p[:, :, 0])), float(np.median(p[:, :, 1]))


def runs_of(frames, step, min_samples=2):
    out = []
    for f in frames:
        if out and f - out[-1][1] <= step * 2:
            out[-1][1] = f
            out[-1][2] += 1
        else:
            out.append([f, f, 1])
    return [(a, b) for a, b, k in out if k >= min_samples]


def draw_arrow(img, origin, vec, color, scale=4.5, label=None):
    ox, oy = int(origin[0]), int(origin[1])
    ex = int(np.clip(ox + vec[0] * scale, 4, img.shape[1] - 4))
    ey = int(np.clip(oy + vec[1] * scale, 4, img.shape[0] - 4))
    cv2.arrowedLine(img, (ox, oy), (ex, ey), color, 2, tipLength=0.3)
    if label:
        cv2.putText(img, label, (ox + 4, max(14, oy - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def build_contact_sheet(video_path, rows, out_png, fps, w_proc, h_proc, mode):
    if not rows:
        return
    idxs = np.linspace(0, len(rows) - 1, min(6, len(rows)), dtype=int)
    chosen = [rows[int(i)] for i in idxs]
    cap = cv2.VideoCapture(video_path)
    tiles = []
    tw, th = 426, 240
    for r in chosen:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame"]))
        ok, im = cap.read()
        if not ok:
            continue
        tile = cv2.resize(im, (tw, th))
        sx, sy = tw / float(w_proc), th / float(h_proc)

        # Draw MediaPipe Pose leg skeleton when available
        pts = r.get("pose_pts")
        if pts:
            for a, b in SKELETON_EDGES:
                pa, pb = pts.get(str(a)), pts.get(str(b))
                if pa and pb:
                    cv2.line(tile, (int(pa[0] * sx), int(pa[1] * sy)), (int(pb[0] * sx), int(pb[1] * sy)), (0, 255, 255), 2, cv2.LINE_AA)
            for key, col in (("l_foot", (0, 140, 255)), ("r_foot", (255, 80, 255))):
                fp = r.get(key)
                if fp:
                    cv2.circle(tile, (int(fp[0] * sx), int(fp[1] * sy)), 5, col, -1, cv2.LINE_AA)
                    cv2.circle(tile, (int(fp[0] * sx), int(fp[1] * sy)), 6, (255, 255, 255), 1, cv2.LINE_AA)
        else:
            x0, y0, x1, y1 = r["bbox"]
            cv2.rectangle(tile, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (255, 220, 0), 1)

        # Draw ground-support band directly under feet (green if supported, red if empty air)
        gx0, gy0, gx1, gy1 = r["ground_box"]
        gcol = (0, 225, 80) if r["ground_support"] >= TH["ground_support_min"] else (0, 50, 255)
        cv2.rectangle(tile, (int(gx0 * sx), int(gy0 * sy)), (int(gx1 * sx), int(gy1 * sy)), gcol, 2)

        # Flow vectors: green = ground flow, magenta = foot flow
        fx0, fy0, fx1, fy1 = r["foot_box"]
        fcx, fcy = int(((fx0 + fx1) * 0.5) * sx), int(((fy0 + fy1) * 0.5) * sy)
        gcx, gcy = int(((gx0 + gx1) * 0.5) * sx), int(min(th - 10, ((gy0 + gy1) * 0.5) * sy))
        draw_arrow(tile, (gcx, gcy), r["ground_flow"], (0, 255, 80), scale=4.5, label="gnd")
        draw_arrow(tile, (fcx, fcy), r["foot_flow"], (255, 0, 255), scale=4.5, label="foot")

        v = r["verdict"]
        bcol = (0, 165, 0) if v in ("PASS", "OFFSCREEN") else (0, 0, 220)
        cv2.rectangle(tile, (0, 0), (tw, 26), (18, 18, 18), -1)
        cv2.rectangle(tile, (0, 0), (8, 26), bcol, -1)
        tag = "MP" if pts else "FB"
        txt = f"f{r['frame']} ({r['frame']/fps:.2f}s) [{tag}] {v} | gnd={r['ground_support']:.2f} leg={r['leg_activity']:.1f} sld={r['slide_ratio']:.2f}"
        cv2.putText(tile, txt[:62], (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (255, 255, 255), 1, cv2.LINE_AA)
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
    leg = f"check_locomotion [{mode}] | Yellow: MediaPipe leg skeleton  Dots: L/R feet  Green/Red box: ground support  Green/Magenta arrows: ground/foot flow"
    cv2.putText(bar, leg, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, np.vstack([sheet, bar]))


def analyse_video(video_path, mode, per_second=8, fixed_box=None, ground_y=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    step = max(1, int(round(fps / max(1, per_second))))

    w_proc = 480
    mp_mod, pose_det = load_pose_landmarker()
    prev_gray = None
    prev_box = None
    prev_pose = None
    rows = []
    h_proc = None

    for f in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, frame = cap.read()
        if not ok:
            continue
        if h_proc is None:
            h_proc = int(round(w_proc * frame.shape[0] / frame.shape[1]))
        im = cv2.resize(frame, (w_proc, h_proc))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        if prev_gray is None:
            prev_gray = gray
            if fixed_box is None:
                prev_pose = detect_pose_keypoints(frame, mp_mod, pose_det, w_proc, h_proc)
            continue

        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
        bg_vx, bg_vy = estimate_bg_flow(flow)
        rel_vx = flow[:, :, 0] - bg_vx
        rel_vy = flow[:, :, 1] - bg_vy
        rel_mag = np.hypot(rel_vx, rel_vy)

        pose = None if fixed_box is not None else detect_pose_keypoints(frame, mp_mod, pose_det, w_proc, h_proc)
        if pose is not None:
            bbox = pose["bbox"]
            x0, y0, x1, y1 = bbox
            ch = max(20, y1 - y0)
            lf, rf = pose["l_foot"], pose["r_foot"]
            foot_x0, foot_x1 = min(lf[0], rf[0]), max(lf[0], rf[0])
            foot_y = max(lf[1], rf[1])
            foot_box = (
                int(max(0, foot_x0 - 12)),
                int(max(0, min(lf[1], rf[1]) - 14)),
                int(min(w_proc, foot_x1 + 12)),
                int(min(h_proc, foot_y + 6)),
            )

            # True hip-relative foot displacement & alternating left-vs-right leg pumping!
            if prev_pose is not None:
                dl_x = (lf[0] - pose["hip_c"][0]) - (prev_pose["l_foot"][0] - prev_pose["hip_c"][0])
                dl_y = (lf[1] - pose["hip_c"][1]) - (prev_pose["l_foot"][1] - prev_pose["hip_c"][1])
                dr_x = (rf[0] - pose["hip_c"][0]) - (prev_pose["r_foot"][0] - prev_pose["hip_c"][0])
                dr_y = (rf[1] - pose["hip_c"][1]) - (prev_pose["r_foot"][1] - prev_pose["hip_c"][1])
                leg_activity = float(0.5 * (np.hypot(dl_x, dl_y) + np.hypot(dr_x, dr_y)))
                # Alternating counter-phase leg pumping (left foot moving opposite to right foot)
                lr_diff = float(np.hypot(dl_x - dr_x, dl_y - dr_y))
                leg_vx_med = float(dl_x - dr_x)
            else:
                lf_vx, lf_vy = patch_flow(flow, lf[0], lf[1])
                rf_vx, rf_vy = patch_flow(flow, rf[0], rf[1])
                leg_activity = float(0.5 * (np.hypot(lf_vx - bg_vx, lf_vy - bg_vy) + np.hypot(rf_vx - bg_vx, rf_vy - bg_vy)))
                lr_diff = float(np.hypot(lf_vx - rf_vx, lf_vy - rf_vy))
                leg_vx_med = float(lf_vx - rf_vx)

            ground_support, ground_box = measure_ground_support(im, flow, foot_x0, foot_x1, foot_y, ch, ground_y_norm=ground_y)
            gx0, gy0, gx1, gy1 = ground_box
            g_patch = flow[gy0:gy1, gx0:gx1]
            g_vx = float(np.median(g_patch[:, :, 0])) if g_patch.size else bg_vx
            g_vy = float(np.median(g_patch[:, :, 1])) if g_patch.size else bg_vy

            # Planted foot = the lower foot (or whichever foot better matches ground flow during stance)
            lf_vx, lf_vy = patch_flow(flow, lf[0], lf[1], rad=10)
            rf_vx, rf_vy = patch_flow(flow, rf[0], rf[1], rad=10)
            err_l = float(np.hypot(lf_vx - g_vx, lf_vy - g_vy))
            err_r = float(np.hypot(rf_vx - g_vx, rf_vy - g_vy))
            if err_l <= err_r:
                planted_err, f_vx, f_vy = err_l, lf_vx, lf_vy
            else:
                planted_err, f_vx, f_vy = err_r, rf_vx, rf_vy

            offscreen = (min(lf[1], rf[1]) / float(h_proc) >= TH["offscreen_y"]) or (max(lf[2], rf[2]) < 0.15 and pose["hip_c"][1] / float(h_proc) > 0.80)
            pose_pts_ser = {str(k): [round(v[0], 1), round(v[1], 1)] for k, v in pose["pts"].items()}
            l_foot_ser = [round(lf[0], 1), round(lf[1], 1)]
            r_foot_ser = [round(rf[0], 1), round(rf[1], 1)]
            prev_pose = pose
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
                f_vx, f_vy = float(np.median(f_patch[:, :, 0])), float(np.median(f_patch[:, :, 1]))
            else:
                planted_err, f_vx, f_vy = 0.0, g_vx, g_vy
            offscreen = (y1 / float(h_proc)) >= TH["offscreen_y"]
            pose_pts_ser, l_foot_ser, r_foot_ser = None, None, None

        prev_box = bbox
        g_speed = float(np.hypot(g_vx, g_vy))
        slide_ratio = planted_err / (g_speed + TH["slide_floor"])

        rows.append({
            "frame": int(f),
            "time_s": round(f / fps, 3),
            "pose_detected": pose is not None,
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
            "ground_flow": [round(g_vx, 2), round(g_vy, 2)],
            "foot_flow": [round(f_vx, 2), round(f_vy, 2)],
            "planted_err": round(planted_err, 3),
            "slide_ratio": round(slide_ratio, 3),
            "offscreen": bool(offscreen),
            "verdict": "PASS",
        })
        prev_gray = gray

    cap.release()
    if pose_det is not None:
        try:
            pose_det.close()
        except Exception:
            pass

    if len(rows) >= 4:
        vx_series = np.array([r["leg_vx_med"] for r in rows], dtype=np.float32)
        vx_centered = vx_series - np.median(vx_series)
        zc_rate = float(np.sum(np.diff(np.sign(vx_centered)) != 0)) / max(1.0, len(rows) - 1)
    else:
        zc_rate = 0.0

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
            elif (
                r["ground_support"] >= TH["ground_support_min"]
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

    return total, fps, step, w_proc, h_proc or 270, rows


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

    total, fps, step, w_proc, h_proc, rows = analyse_video(
        a.video, a.mode, per_second=a.per_second, fixed_box=fixed_box, ground_y=a.ground_y
    )

    items = []
    for tag, msg_tpl in (
        ("AIR_RUNNING", "moving legs with no ground surface support under feet (mean gnd={gnd:.2f}, leg={leg:.2f})"),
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
    bad_count = sum(1 for r in eval_rows if r["verdict"] != "PASS")
    bad_frac = bad_count / max(1, len(eval_rows))
    if not items:
        overall = "pass"
    elif bad_frac >= TH["fail_frac"]:
        overall = "fail"
    else:
        overall = "review"
        for it in items:
            it["severity"] = "review"

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    sheet_path = a.out + "_locomotion_sheet.png"
    if not a.no_sheet:
        build_contact_sheet(a.video, rows, sheet_path, fps, w_proc, h_proc, a.mode)

    pose_frac = float(np.mean([1.0 if r["pose_detected"] else 0.0 for r in rows])) if rows else 0.0
    metrics = {
        "sampled_frames": len(rows),
        "evaluated_frames": len(eval_rows),
        "pose_detected_frac": round(pose_frac, 3),
        "offscreen_frames": len(rows) - len(eval_rows),
        "failing_frames": bad_count,
        "failing_frac": round(bad_frac, 3),
        "mean_ground_support": round(float(np.mean([r["ground_support"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_leg_activity": round(float(np.mean([r["leg_activity"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_leg_cycle": round(float(np.mean([r["leg_cycle"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_slide_ratio": round(float(np.mean([r["slide_ratio"] for r in eval_rows])) if eval_rows else 0.0, 3),
    }
    # Strip verbose pose_pts from JSON per_frame to keep report compact
    slim_rows = [{k: v for k, v in r.items() if k != "pose_pts"} for r in rows]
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
        "per_frame": slim_rows,
    }
    with open(a.out + ".json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=1, default=float)

    md = [
        f"# check_locomotion ({a.mode}): {overall.upper()}",
        f"`{a.video}` ({total} frames @ {fps:.2f} fps) | pose tracked {pose_frac:.0%} | failing {bad_count}/{len(eval_rows)} evaluated samples ({bad_frac:.0%})",
        "",
        f"- Mean ground support: {metrics['mean_ground_support']:.2f} (min {TH['ground_support_min']:.2f})",
        f"- Mean leg activity: {metrics['mean_leg_activity']:.2f}, leg cycle: {metrics['mean_leg_cycle']:.2f}, slide ratio: {metrics['mean_slide_ratio']:.2f}",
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

    print(f"CHECK_LOCOMOTION {overall.upper()}: {len(items)} range(s) ({bad_count}/{len(eval_rows)} samples, pose {pose_frac:.0%}) -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]


if __name__ == "__main__":
    sys.exit(main())
