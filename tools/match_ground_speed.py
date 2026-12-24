#!/usr/bin/env python3
"""Deterministic auto-speed-matching background compositor for running/walking character shots.

Measures the runner's planted-foot (stance-phase) horizontal velocity directly from a separately animated
character clip using MediaPipe Pose Landmarker (reusing check_locomotion.py's exact stance tracker), then
scrolls a tileable ground background at the exact 1:1 matching pixel speed so foot-slip is eliminated
automatically with zero manual speed tuning.

    match_ground_speed.py --fg vance_run_rgba.mov --bg temple_floor.png --out shots/S05_v3.mp4 --verify
    match_ground_speed.py --fg vance_greenscreen.mp4 --bg floor.png --bg-far temple_far.png --out shots/S05_v3.mp4 --verify

SAFEGUARD (SEPARATE-CHARACTER REQUIREMENT):
  --fg MUST have either:
    1. A genuinely transparent background (RGBA .mov/.webm or RGBA PNG sequence with real transparent pixels), OR
    2. A clean solid or near-solid chroma/matte backdrop (e.g. green-screen, blue-screen, magenta, or uniform
       studio color), verified by high border color uniformity, which is keyed cleanly with spill suppression.
  If --fg has NEITHER (no usable alpha and a textured/baked-in scene), this script fails gracefully with a clear
  error and warning, exits non-zero (exit 2), and NEVER creates or modifies --out.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import check_locomotion as cl

ALPHA_PIX_FMTS = (
    "rgba", "bgra", "argb", "abgr", "rgba64", "bgra64",
    "yuva", "gbrap", "ya8", "ya16", "pal8",
)


def fail_unseparated(fg_path, detail):
    sys.stderr.write(
        f"ERROR: --fg '{fg_path}' cannot be composited ({detail}).\n"
        "WARNING: match_ground_speed.py requires a character clip animated/rendered separately with either:\n"
        "         (1) a genuinely transparent background (RGBA .mov/.webm or RGBA PNG sequence), or\n"
        "         (2) a clean solid or near-solid chroma/matte backdrop (green-screen, blue-screen, studio color).\n"
        "         Normal baked-in textured scenes are rejected. Output file was NOT created or modified.\n"
    )
    sys.exit(2)


def list_png_sequence(fg_path):
    if os.path.isdir(fg_path):
        return sorted(glob.glob(os.path.join(fg_path, "*.png")))
    if "*" in fg_path or "?" in fg_path:
        return sorted(glob.glob(fg_path))
    if "%" in fg_path and fg_path.lower().endswith(".png"):
        base_glob = fg_path[: fg_path.index("%")] + "*.png"
        return sorted(glob.glob(base_glob))
    return None


def probe_video(video_path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,pix_fmt,r_frame_rate,nb_frames",
        "-of", "json", video_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"ERROR: ffprobe failed on '{video_path}': {res.stderr.strip()}")
    info = json.loads(res.stdout)
    streams = info.get("streams") or []
    if not streams:
        sys.exit(f"ERROR: no video stream found in '{video_path}'")
    st = streams[0]
    W, H = int(st["width"]), int(st["height"])
    pix_fmt = str(st.get("pix_fmt", "")).lower()
    rfr = str(st.get("r_frame_rate", "24/1"))
    if "/" in rfr:
        a, b = rfr.split("/", 1)
        fps = float(a) / max(1.0, float(b))
    else:
        fps = float(rfr or 24.0)
    return W, H, fps, pix_fmt


def border_pixels(bgr):
    """Sample outer frame border pixels (top/left/right 8%, bottom 4%) to test backdrop uniformity."""
    H, W = bgr.shape[:2]
    tb = max(4, int(0.08 * H))
    bb = max(3, int(0.04 * H))
    sb = max(4, int(0.08 * W))
    return np.concatenate([
        bgr[:tb, :, :].reshape(-1, 3),
        bgr[H - bb :, :, :].reshape(-1, 3),
        bgr[tb : H - bb, :sb, :].reshape(-1, 3),
        bgr[tb : H - bb, W - sb :, :].reshape(-1, 3),
    ], axis=0)


def parse_hex_color(hex_str):
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        sys.exit(f"ERROR: invalid --chroma-key hex color '{hex_str}' (expected #RRGGBB)")
    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    return np.array([b, g, r], dtype=np.uint8)


def detect_solid_backdrop(frames_bgr, key_hex=None, min_uniformity=0.80, tol_de=18.0):
    """Check whether frames_bgr share a clean solid or near-solid backdrop along the borders.
    Returns (is_solid, key_bgr, key_lab, uniformity, drift).
    """
    n = len(frames_bgr)
    idxs = np.linspace(0, n - 1, min(5, n), dtype=int)
    sample_labs = []
    sample_bgrs = []
    for i in idxs:
        bp = border_pixels(frames_bgr[i])
        bp_lab = cv2.cvtColor(bp.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
        sample_labs.append(bp_lab)
        sample_bgrs.append(bp)

    if key_hex is not None:
        key_bgr = parse_hex_color(key_hex)
        key_lab = cv2.cvtColor(key_bgr.reshape(1, 1, 3), cv2.COLOR_BGR2LAB).reshape(3).astype(np.float32)
    else:
        all_lab = np.concatenate(sample_labs, axis=0)
        all_bgr = np.concatenate(sample_bgrs, axis=0)
        key_lab = np.median(all_lab, axis=0).astype(np.float32)
        key_bgr = np.median(all_bgr, axis=0).astype(np.uint8)

    unifs = []
    med_labs = []
    for bp_lab in sample_labs:
        # Perceptual distance in OpenCV Lab (chroma weighted slightly higher than luminance for slight studio lighting gradients)
        dL = (bp_lab[:, 0] - key_lab[0]) * 0.65
        da = (bp_lab[:, 1] - key_lab[1]) * 1.15
        db = (bp_lab[:, 2] - key_lab[2]) * 1.15
        de = np.sqrt(dL * dL + da * da + db * db)
        unifs.append(float(np.mean(de <= tol_de)))
        med_labs.append(np.median(bp_lab, axis=0))

    uniformity = float(np.median(unifs))
    drift = float(np.max([np.linalg.norm(m - key_lab) for m in med_labs])) if med_labs else 0.0
    is_solid = (uniformity >= min_uniformity) and (drift <= 18.0)
    return is_solid, key_bgr, key_lab, uniformity, drift


def key_solid_backdrop_frame(bgr, key_bgr, key_lab, low_thr=20.0, high_thr=34.0):
    """Key a solid/near-solid backdrop cleanly into straight RGBA with green/blue/magenta spill suppression."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    dL = (lab[:, :, 0] - key_lab[0]) * 0.55
    da = (lab[:, :, 1] - key_lab[1]) * 1.25
    db = (lab[:, :, 2] - key_lab[2]) * 1.25
    dist = np.sqrt(dL * dL + da * da + db * db)

    # Also boost separation for classic green/blue chroma screens using channel dominance
    kb, kg, kr = float(key_bgr[0]), float(key_bgr[1]), float(key_bgr[2])
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)

    is_green = (kg > kr + 28) and (kg > kb + 28)
    is_blue = (kb > kr + 28) and (kb > kg + 28)
    is_magenta = (kr > kg + 28) and (kb > kg + 28)

    if is_green:
        g_excess = g - np.maximum(r, b)
        # Pixels with strong green dominance are backdrop even if slightly shadowed
        alpha_f = np.clip((dist - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)
        alpha_g = np.clip((26.0 - g_excess) / 18.0, 0.0, 1.0)
        alpha_f = np.minimum(alpha_f, np.where(g_excess > 24.0, alpha_g, 1.0))
    elif is_blue:
        b_excess = b - np.maximum(r, g)
        alpha_f = np.clip((dist - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)
        alpha_b = np.clip((26.0 - b_excess) / 18.0, 0.0, 1.0)
        alpha_f = np.minimum(alpha_f, np.where(b_excess > 24.0, alpha_b, 1.0))
    else:
        alpha_f = np.clip((dist - low_thr) / max(1.0, high_thr - low_thr), 0.0, 1.0)

    # Clean tiny isolated background speckles without eroding thin anime limbs
    a_u8 = np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)
    hard = (a_u8 > 24).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(hard)
    min_area = max(32, int(0.00025 * bgr.shape[0] * bgr.shape[1]))
    for cid in range(1, num):
        if stats[cid, cv2.CC_STAT_AREA] < min_area:
            a_u8[labels == cid] = 0

    # Slight 1-px edge feather to avoid jagged alias lines
    a_u8 = cv2.GaussianBlur(a_u8, (3, 3), 0.6)

    # Spill suppression on foreground & semi-transparent edge pixels
    out_r, out_g, out_b = r.copy(), g.copy(), b.copy()
    if is_green:
        spill = np.maximum(0.0, out_g - np.maximum(out_r, out_b))
        out_g = out_g - spill * 0.92
    elif is_blue:
        spill = np.maximum(0.0, out_b - np.maximum(out_r, out_g))
        out_b = out_b - spill * 0.92
    elif is_magenta:
        lim = out_g + 12.0
        edge = (a_u8 > 0) & (a_u8 < 245)
        out_r = np.where(edge, np.minimum(out_r, lim), out_r)
        out_b = np.where(edge, np.minimum(out_b, lim), out_b)

    rgba = np.stack([
        np.clip(out_r, 0, 255).astype(np.uint8),
        np.clip(out_g, 0, 255).astype(np.uint8),
        np.clip(out_b, 0, 255).astype(np.uint8),
        a_u8,
    ], axis=-1)
    return rgba


def load_foreground_strict(fg_path, fps_override=None, chroma_key=None, min_transparent_frac=0.15, min_border_uniformity=0.80):
    """Load --fg as RGBA frames ONLY if it has either:
      (1) a genuinely transparent background (real alpha channel), OR
      (2) a verified clean solid or near-solid chroma/matte backdrop.
    Rejects normal baked-in textured scenes cleanly without touching --out.
    """
    if not os.path.exists(fg_path) and not ("*" in fg_path or "%" in fg_path):
        sys.exit(f"ERROR: --fg path not found: '{fg_path}'")

    pngs = list_png_sequence(fg_path)
    if pngs is not None:
        if not pngs:
            sys.exit(f"ERROR: no PNG files found for --fg '{fg_path}'")
        first = cv2.imread(pngs[0], cv2.IMREAD_UNCHANGED)
        if first is None:
            sys.exit(f"ERROR: failed to read PNG '{pngs[0]}'")
        H, W = first.shape[:2]
        fps = float(fps_override or 24.0)

        # Try Case 1: real alpha channel
        if first.ndim == 3 and first.shape[2] == 4 and chroma_key is None:
            sample_idxs = np.linspace(0, len(pngs) - 1, min(5, len(pngs)), dtype=int)
            trans_fracs, fg_fracs = [], []
            for idx in sample_idxs:
                im = cv2.imread(pngs[idx], cv2.IMREAD_UNCHANGED)
                if im is not None and im.ndim == 3 and im.shape[2] == 4:
                    trans_fracs.append(float(np.mean(im[:, :, 3] < 16)))
                    fg_fracs.append(float(np.mean(im[:, :, 3] > 200)))
            med_trans = float(np.median(trans_fracs)) if trans_fracs else 0.0
            med_fg = float(np.median(fg_fracs)) if fg_fracs else 0.0
            if med_trans >= min_transparent_frac and med_fg >= 0.005:
                frames = [cv2.cvtColor(cv2.imread(p, cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA) for p in pngs]
                return frames, W, H, fps, f"alpha ({med_trans*100:.0f}% transparent)"

        # Try Case 2: clean solid/near-solid backdrop on PNGs
        frames_bgr = [cv2.imread(p, cv2.IMREAD_COLOR) for p in pngs]
        is_solid, key_bgr, key_lab, unif, drift = detect_solid_backdrop(frames_bgr, key_hex=chroma_key, min_uniformity=min_border_uniformity)
        if not is_solid:
            fail_unseparated(fg_path, f"no usable alpha channel and border is not a clean solid backdrop (border uniformity={unif*100:.1f}%, need >= {min_border_uniformity*100:.0f}%)")
        frames_rgba = [key_solid_backdrop_frame(f, key_bgr, key_lab) for f in frames_bgr]
        return frames_rgba, W, H, fps, f"solid-backdrop RGB=({int(key_bgr[2])},{int(key_bgr[1])},{int(key_bgr[0])}) (uniformity={unif*100:.0f}%)"

    # Video file path
    W, H, fps, pix_fmt = probe_video(fg_path)
    if fps_override is not None:
        fps = float(fps_override)

    # Try Case 1: video with real alpha channel
    has_alpha_fmt = any(pix_fmt.startswith(p) for p in ALPHA_PIX_FMTS)
    if has_alpha_fmt and chroma_key is None:
        cmd = ["ffmpeg", "-v", "error", "-i", fg_path, "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            sys.exit(f"ERROR: ffmpeg failed decoding RGBA frames from '{fg_path}': {proc.stderr.decode('utf-8', 'ignore').strip()}")
        frame_bytes = W * H * 4
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames < 2:
            sys.exit(f"ERROR: decoded fewer than 2 frames ({n_frames}) from '{fg_path}'")
        raw = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, H, W, 4))
        sample_idxs = np.linspace(0, n_frames - 1, min(5, n_frames), dtype=int)
        med_trans = float(np.median([np.mean(raw[i, :, :, 3] < 16) for i in sample_idxs]))
        med_fg = float(np.median([np.mean(raw[i, :, :, 3] > 200) for i in sample_idxs]))
        if med_trans >= min_transparent_frac and med_fg >= 0.005:
            return [raw[i].copy() for i in range(n_frames)], W, H, fps, f"alpha '{pix_fmt}' ({med_trans*100:.0f}% transparent)"
        # Alpha channel existed but was opaque everywhere — fall through to check if it's a solid backdrop!

    # Try Case 2: solid or near-solid chroma/matte backdrop
    cap = cv2.VideoCapture(fg_path)
    if not cap.isOpened():
        sys.exit(f"ERROR: cannot open video '{fg_path}'")
    frames_bgr = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr.append(fr)
    cap.release()
    if len(frames_bgr) < 2:
        sys.exit(f"ERROR: decoded fewer than 2 frames from '{fg_path}'")

    is_solid, key_bgr, key_lab, unif, drift = detect_solid_backdrop(frames_bgr, key_hex=chroma_key, min_uniformity=min_border_uniformity)
    if not is_solid:
        fail_unseparated(
            fg_path,
            f"pix_fmt='{pix_fmt}' has no transparent alpha and backdrop is textured/non-uniform "
            f"(border uniformity={unif*100:.1f}%, drift={drift:.1f}; need uniformity >= {min_border_uniformity*100:.0f}%)",
        )

    frames_rgba = [key_solid_backdrop_frame(f, key_bgr, key_lab) for f in frames_bgr]
    sample_idxs = np.linspace(0, len(frames_rgba) - 1, min(5, len(frames_rgba)), dtype=int)
    med_trans = float(np.median([np.mean(frames_rgba[i][:, :, 3] < 24) for i in sample_idxs]))
    med_fg = float(np.median([np.mean(frames_rgba[i][:, :, 3] > 200) for i in sample_idxs]))
    if med_trans < min_transparent_frac or med_fg < 0.01:
        fail_unseparated(
            fg_path,
            f"keying solid backdrop produced invalid matte (transparent={med_trans*100:.1f}%, fg={med_fg*100:.1f}%)",
        )
    return frames_rgba, W, H, fps, f"solid-backdrop RGB=({int(key_bgr[2])},{int(key_bgr[1])},{int(key_bgr[0])}) (uniformity={unif*100:.0f}%, bg={med_trans*100:.0f}%)"


def detect_fg_stance_curve(frames_rgba, W, H, speed_mode="constant", fg_ground_y=None):
    """Run MediaPipe Pose Landmarker (from check_locomotion.py) on RGBA character frames composited
    over a neutral gray canvas, returning stance velocity curve v_bg[0..N-1], median speed, and y_ground_fg.
    """
    mp_mod, pose_det = cl.load_pose_landmarker()
    if mp_mod is None or pose_det is None:
        sys.exit("ERROR: MediaPipe Pose Landmarker model not found (run setup_envs.sh to install models/pose_landmarker_lite.task)")

    n = len(frames_rgba)
    poses = []
    bg_neutral = np.full((H, W, 3), 128.0, dtype=np.float32)
    for rgba in frames_rgba:
        a = rgba[:, :, 3:4].astype(np.float32) / 255.0
        rgb = rgba[:, :, :3].astype(np.float32) * a + bg_neutral * (1.0 - a)
        bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        poses.append(cl.detect_pose_keypoints(bgr, mp_mod, pose_det, W, H))
    try:
        pose_det.close()
    except Exception:
        pass

    valid_poses = [p for p in poses if p is not None]
    if len(valid_poses) < 3:
        sys.exit(f"ERROR: MediaPipe Pose detected the runner in too few frames ({len(valid_poses)}/{n}) to measure stance speed")

    valid_y = [max(p["l_foot"][1], p["r_foot"][1]) for p in valid_poses]
    y_ground_fg = float(fg_ground_y * H) if (fg_ground_y is not None and fg_ground_y <= 1.0) else (
        float(fg_ground_y) if fg_ground_y is not None else float(np.percentile(valid_y, 75))
    )
    med_leg = float(np.median([p["leg_len"] for p in valid_poses]))
    tol = cl.TH["stance_y_tol_leg"] * med_leg
    max_step_dx = 0.45 * med_leg

    cands = []
    raw_planted = [("none", 0.0)] * n
    for i in range(1, n):
        p0, p1 = poses[i - 1], poses[i]
        if p0 is None or p1 is None:
            continue
        l_near = (y_ground_fg - p1["l_foot"][1]) <= tol and (y_ground_fg - p0["l_foot"][1]) <= tol
        r_near = (y_ground_fg - p1["r_foot"][1]) <= tol and (y_ground_fg - p0["r_foot"][1]) <= tol
        dlx = p1["l_foot"][0] - p0["l_foot"][0]
        drx = p1["r_foot"][0] - p0["r_foot"][0]
        if l_near and r_near:
            foot, fdx = ("L", dlx) if p1["l_foot"][1] >= p1["r_foot"][1] else ("R", drx)
        elif l_near:
            foot, fdx = "L", dlx
        elif r_near:
            foot, fdx = "R", drx
        else:
            continue
        if abs(fdx) < max_step_dx:
            raw_planted[i] = (foot, float(fdx))
            cands.append(float(fdx))

    if not cands:
        sys.exit("ERROR: no stance-phase frames detected on --fg; cannot measure running speed automatically")

    med_cand = float(np.median(cands))
    dom_sign = float(np.sign(med_cand)) if abs(med_cand) >= 1.0 else -1.0

    stance_idx, stance_vals = [], []
    for i in range(1, n):
        foot, fdx = raw_planted[i]
        if foot != "none" and (abs(med_cand) < 1.5 or fdx * dom_sign > 0):
            stance_idx.append(i)
            stance_vals.append(fdx)

    if not stance_vals:
        sys.exit("ERROR: no consistent stance-phase foot velocity detected on --fg")

    smooth_vals = list(stance_vals)
    for k in range(len(stance_idx)):
        vs = [stance_vals[k]]
        if k > 0 and stance_idx[k] - stance_idx[k - 1] == 1:
            vs.append(stance_vals[k - 1])
        if k + 1 < len(stance_idx) and stance_idx[k + 1] - stance_idx[k] == 1:
            vs.append(stance_vals[k + 1])
        smooth_vals[k] = float(np.median(vs))

    med_speed = float(np.median(smooth_vals))

    if speed_mode == "per-frame" and len(stance_idx) >= 2:
        lo = min(med_speed * 0.55, med_speed * 1.45)
        hi = max(med_speed * 0.55, med_speed * 1.45)
        clamped = np.clip(np.array(smooth_vals, dtype=np.float64), lo, hi)
        xs = np.arange(n, dtype=np.float64)
        v_curve = np.interp(xs, np.array(stance_idx, dtype=np.float64), clamped)
        k_gauss = np.array([0.06136, 0.24477, 0.38774, 0.24477, 0.06136], dtype=np.float64)
        v_curve = np.convolve(np.pad(v_curve, 2, mode="edge"), k_gauss, mode="valid")
        v_curve[0] = 0.0
    else:
        v_curve = np.full(n, med_speed, dtype=np.float64)
        v_curve[0] = 0.0

    return {
        "v_curve": v_curve,
        "median_stance_speed": med_speed,
        "stance_count": len(stance_idx),
        "pose_count": len(valid_poses),
        "y_ground_fg": y_ground_fg,
        "med_leg": med_leg,
        "poses": poses,
    }


def prepare_tileable_bg(bg_path, target_w, target_h, mirror_tile=False):
    im = cv2.imread(bg_path, cv2.IMREAD_UNCHANGED)
    if im is None:
        sys.exit(f"ERROR: cannot open background image: '{bg_path}'")
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    h0, w0 = im.shape[:2]
    scale = target_h / float(h0)
    new_w = max(target_w, int(round(w0 * scale)))
    im = cv2.resize(im, (new_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    if mirror_tile:
        im = np.hstack([im, cv2.flip(im, 1)])
    else:
        edge_diff = float(np.mean(np.abs(im[:, :3, :3].astype(np.float32) - im[:, -3:, :3].astype(np.float32))))
        if edge_diff > 18.0:
            im = np.hstack([im, cv2.flip(im, 1)])
    return im


def sample_scrolled_tile(tile, x_offset, out_w):
    H, TW = tile.shape[:2]
    xs = (np.arange(out_w, dtype=np.float32) - float(x_offset)) % float(TW)
    padded = np.hstack([tile, tile[:, :2]])
    map_x = np.broadcast_to(xs[None, :], (H, out_w)).astype(np.float32)
    map_y = np.broadcast_to(np.arange(H, dtype=np.float32)[:, None], (H, out_w)).astype(np.float32)
    return cv2.remap(padded, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def add_contact_shadow(canvas_bgr, pose, y_ground, med_leg, dy_shift=0.0):
    if pose is None:
        return canvas_bgr
    H, W = canvas_bgr.shape[:2]
    shadow_mask = np.zeros((H, W), dtype=np.float32)
    for key in ("l_foot", "r_foot"):
        fx, fy, _ = pose[key]
        fy_s = fy + dy_shift
        dist = max(0.0, y_ground - fy_s)
        prox = float(np.clip(1.0 - dist / max(24.0, 0.28 * med_leg), 0.0, 1.0))
        if prox <= 0.05:
            continue
        rx = int(max(14, 0.11 * med_leg * (0.7 + 0.3 * prox)))
        ry = int(max(5, 0.032 * med_leg))
        cx = int(np.clip(fx, 0, W - 1))
        cy = int(np.clip(y_ground + 2, 0, H - 1))
        tmp = np.zeros((H, W), dtype=np.float32)
        cv2.ellipse(tmp, (cx, cy), (rx, ry), 0, 0, 360, 0.42 * prox, -1)
        shadow_mask = np.maximum(shadow_mask, tmp)
    if float(shadow_mask.max()) > 0.01:
        shadow_mask = cv2.GaussianBlur(shadow_mask, (0, 0), sigmaX=7.0, sigmaY=3.0)
        canvas_bgr = (canvas_bgr.astype(np.float32) * (1.0 - shadow_mask[:, :, None])).astype(np.uint8)
    return canvas_bgr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--fg", required=True, help="separately animated character clip (transparent RGBA .mov/.webm/PNGs, or clean solid-backdrop video/PNGs)")
    ap.add_argument("--bg", required=True, help="ground/midground background image (wide or tileable PNG/JPG)")
    ap.add_argument("--bg-far", default=None, help="optional far background layer for parallax depth")
    ap.add_argument("--far-parallax", type=float, default=0.35, help="scroll speed multiplier for --bg-far (default 0.35)")
    ap.add_argument("--out", required=True, help="output composited MP4 path")
    ap.add_argument("--fps", type=float, default=None, help="optional FPS override (default: match --fg, or 24 for PNG sequence)")
    ap.add_argument("--ground-y", type=float, default=None, help="optional target ground Y in background (px or 0..1); aligns runner feet to it")
    ap.add_argument("--speed-mode", choices=("constant", "per-frame"), default="constant", help="constant median stance speed (default) or smooth per-frame stance tracking")
    ap.add_argument("--chroma-key", default=None, help="optional explicit backdrop hex color #RRGGBB (default: auto-detect alpha or solid backdrop)")
    ap.add_argument("--mirror-tile", action="store_true", help="force horizontal mirror-tiling of --bg for guaranteed zero seam")
    ap.add_argument("--no-shadow", action="store_true", help="disable soft foot contact shadow")
    ap.add_argument("--min-transparent-frac", type=float, default=0.15, help="minimum transparent pixel fraction required after matte check (default 0.15)")
    ap.add_argument("--min-border-uniformity", type=float, default=0.80, help="minimum border color uniformity to accept a solid/near-solid backdrop (default 0.80)")
    ap.add_argument("--verify", action="store_true", help="run check_locomotion.py --mode run on --out after compositing")
    ap.add_argument("--verify-out", default=None, help="optional QA output prefix for --verify (default: <out_stem>_qa)")
    a = ap.parse_args()

    # STEP 1: STRICT SEPARATED-FOREGROUND CHECK (before touching --out or any output dir!)
    frames_rgba, W, H, fps, fg_mode = load_foreground_strict(
        a.fg,
        fps_override=a.fps,
        chroma_key=a.chroma_key,
        min_transparent_frac=a.min_transparent_frac,
        min_border_uniformity=a.min_border_uniformity,
    )

    # STEP 2: Auto-detect runner's stance-phase velocity curve (zero manual speed numbers!)
    stance = detect_fg_stance_curve(frames_rgba, W, H, speed_mode=a.speed_mode)
    v_curve = stance["v_curve"]
    med_speed = stance["median_stance_speed"]
    y_ground_fg = stance["y_ground_fg"]
    med_leg = stance["med_leg"]

    if a.ground_y is not None:
        y_ground_target = float(a.ground_y * H) if a.ground_y <= 1.0 else float(a.ground_y)
        dy_shift = y_ground_target - y_ground_fg
    else:
        y_ground_target = y_ground_fg
        dy_shift = 0.0

    # STEP 3: Prepare tileable ground (and optional far parallax) background
    bg_tile = prepare_tileable_bg(a.bg, W, H, mirror_tile=a.mirror_tile)
    far_tile = prepare_tileable_bg(a.bg_far, W, H, mirror_tile=a.mirror_tile) if a.bg_far else None

    # STEP 4: Composite frames into temp file, then atomically move to --out
    out_dir = os.path.dirname(os.path.abspath(a.out)) or "."
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_out = tempfile.mkstemp(prefix=".match_ground_", suffix=".mp4", dir=out_dir)
    os.close(fd)

    ff_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium",
        "-movflags", "+faststart", tmp_out,
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    x_scroll = 0.0
    x_scroll_far = 0.0
    M_shift = np.float32([[1.0, 0.0, 0.0], [0.0, 1.0, dy_shift]])

    try:
        for i, rgba in enumerate(frames_rgba):
            if i > 0:
                x_scroll += float(v_curve[i])
                x_scroll_far += float(v_curve[i]) * float(a.far_parallax)

            bg_slice = sample_scrolled_tile(bg_tile, x_scroll, W)
            if far_tile is not None:
                far_slice = sample_scrolled_tile(far_tile, x_scroll_far, W)[:, :, :3]
                if bg_slice.shape[2] == 4:
                    ba = bg_slice[:, :, 3:4].astype(np.float32) / 255.0
                    canvas = (bg_slice[:, :, :3].astype(np.float32) * ba + far_slice.astype(np.float32) * (1.0 - ba)).astype(np.uint8)
                else:
                    split_y = max(16, int(y_ground_target - 0.14 * H))
                    feath = max(12, int(0.06 * H))
                    mask = np.zeros((H, 1, 1), dtype=np.float32)
                    mask[min(H, split_y + feath) :, :, :] = 1.0
                    y_ramp = np.arange(max(0, split_y - feath), min(H, split_y + feath))
                    if len(y_ramp) > 0:
                        mask[y_ramp, 0, 0] = np.linspace(0.0, 1.0, len(y_ramp))
                    canvas = (bg_slice[:, :, :3].astype(np.float32) * mask + far_slice.astype(np.float32) * (1.0 - mask)).astype(np.uint8)
            else:
                canvas = bg_slice[:, :, :3].copy()

            if not a.no_shadow:
                canvas = add_contact_shadow(canvas, stance["poses"][i], y_ground_target, med_leg, dy_shift=dy_shift)

            fg_frame = cv2.warpAffine(rgba, M_shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)) if abs(dy_shift) >= 0.5 else rgba
            fg_bgr = cv2.cvtColor(fg_frame[:, :, :3], cv2.COLOR_RGB2BGR).astype(np.float32)
            alpha = fg_frame[:, :, 3:4].astype(np.float32) / 255.0
            comp = np.clip(fg_bgr * alpha + canvas.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
            proc.stdin.write(comp.tobytes())

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", "ignore")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encode failed (rc={rc}): {stderr_out.strip()}")
        shutil.move(tmp_out, a.out)
    except Exception:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise

    print(
        f"MATCH_GROUND_SPEED OK: {len(frames_rgba)} frames @ {fps:.2f}fps ({W}x{H}) | fg={fg_mode} | "
        f"detected stance speed={med_speed:+.2f} px/f ({stance['stance_count']} stance frames, mode={a.speed_mode}) -> {a.out}"
    )

    if a.verify:
        qa_prefix = a.verify_out or (os.path.splitext(a.out)[0] + "_qa")
        cmd = [sys.executable, os.path.join(HERE, "check_locomotion.py"), "--video", a.out, "--mode", "run", "--out", qa_prefix]
        vres = subprocess.run(cmd)
        sys.exit(vres.returncode)


if __name__ == "__main__":
    main()
