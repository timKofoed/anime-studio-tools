#!/usr/bin/env python3
"""Check character locomotion: foot-ground contact, foot sliding, and air-running (including running legs in flight/zero-G).

    check_locomotion.py --video shots/S05.mp4 --mode run --out work/qa/S05_locomotion
    check_locomotion.py --video shots/S05.mp4 --mode zero_g --out work/qa/S05_zero_g
    check_locomotion.py --video shots/S05.mp4 --mode fly --out work/qa/S05_fly --set leg_cycle_min=0.40

Modes:
  run / walk    validate a continuous ground/ledge surface beneath the feet and match planted-foot velocity to
                ground optical flow. Flags AIR_RUNNING (active legs over empty air) and FOOT_SLIDE (planted foot
                velocity mismatches ground flow).
  fly / zero_g  validate that an airborne/zero-G character is not pumping legs in a running cycle without a surface.
                Flags AIR_RUNNING_IN_FLIGHT when cyclic leg pumping occurs while airborne.

Writes <out>.json, <out>.md, and <out>_locomotion_sheet.png (annotated 2x3 contact sheet with foot-contact zone,
ground vs. foot optical-flow vectors, and per-frame verdict).
Last stdout line: CHECK_LOCOMOTION PASS|REVIEW|FAIL: ... -> <out>.json. Exit 0 pass, 1 fail, 2 review.
"""
import argparse, json, os, sys
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ("run", "walk", "fly", "zero_g")

TH = {
    "ground_support_min": 0.30,      # min horizontal ground-plane support score directly beneath feet
    "leg_activity_min": 1.20,        # min relative flow magnitude (px/step at 480w) for active leg motion
    "leg_cycle_min": 0.38,           # min cyclic/alternating leg pumping score for running legs in flight
    "slide_ratio_max": 0.55,         # max |planted_foot_flow - ground_flow| / (|ground_flow| + slide_floor)
    "slide_abs_min": 1.80,           # min absolute foot-vs-ground flow error (px/step at 480w) to flag slide
    "slide_floor": 2.50,             # denominator floor for slide ratio
    "min_run_samples": 3,            # consecutive failing samples required to emit a flagged range
    "offscreen_y": 0.985,             # if character bbox bottom >= this fraction of height, feet are off-screen
    "fail_frac": 0.35,               # fraction of evaluated frames failing to escalate REVIEW -> FAIL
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


def estimate_bg_flow(flow):
    """Robust global camera/background flow from frame borders."""
    h, w = flow.shape[:2]
    b = max(4, h // 8)
    bw = max(4, w // 8)
    border = np.concatenate([
        flow[:b, :, :].reshape(-1, 2),
        flow[h - b :, :, :].reshape(-1, 2),
        flow[:, :bw, :].reshape(-1, 2),
        flow[:, w - bw :, :].reshape(-1, 2),
    ], axis=0)
    return float(np.median(border[:, 0])), float(np.median(border[:, 1]))


def detect_character_head(frame, casc, prev_head=None):
    """Find character head/face (x, y, w, h) via anime cascade or skin-tone face blob."""
    H, W = frame.shape[:2]
    cands = []
    if casc is not None:
        g = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        fs = casc.detectMultiScale(g, 1.08, 3, minSize=(18, 18))
        for (x, y, w, h) in fs:
            cands.append((w * h * 1.5, (int(x), int(y), int(w), int(h))))

    # Skin-tone face fallback (handles 3/4 and profile anime heads where frontal cascade misses)
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    Ss = hsv[:, :, 1]
    skin = ((Y > 95) & (Cr >= 134) & (Cr <= 176) & (Cb >= 92) & (Cb <= 136) & (Ss <= 135)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    num, _, stats, _ = cv2.connectedComponentsWithStats(skin)
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 0.0005 * W * H or area > 0.08 * W * H:
            continue
        if y > 0.78 * H or w < 10 or h < 12:
            continue
        ar = w / float(h)
        if ar < 0.40 or ar > 1.80:
            continue
        # Require warm skin saturation and smooth skin interior (rejects rough gray/tan stone pillars)
        patch_s = Ss[y : y + h, x : x + w]
        if float(patch_s.mean()) < 22.0:
            continue
        patch_g = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
        if float(cv2.Laplacian(patch_g, cv2.CV_32F).std()) > 48.0:
            continue
        # Require dark outline/hair near the face (rejects featureless sky/background patches)
        pad = max(6, int(0.4 * w))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        dark_frac = float((cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 60).mean())
        if dark_frac < 0.18:
            continue
        score = float(area) * (0.6 + dark_frac)
        cands.append((score, (int(x), int(y), int(w), int(h))))

    if not cands:
        return None
    if prev_head is not None:
        px, py, pw, ph = prev_head
        pcx, pcy = px + pw * 0.5, py + ph * 0.5
        scored = []
        for s, box in cands:
            cx, cy = box[0] + box[2] * 0.5, box[1] + box[3] * 0.5
            dist = np.hypot(cx - pcx, cy - pcy) / float(W)
            scored.append((s * float(np.exp(-3.5 * dist)), box))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[0][1]
    cands.sort(key=lambda t: t[0], reverse=True)
    return cands[0][1]


def detect_subject_bbox(frame, rel_mag, casc, prev_box=None, prev_head=None, fixed_box=None):
    """Locate moving character bounding box (x0, y0, x1, y1) and optional head box."""
    H, W = frame.shape[:2]
    if fixed_box is not None:
        bx, by, bw, bh = fixed_box
        return (
            int(np.clip(bx * W, 0, W - 2)),
            int(np.clip(by * H, 0, H - 2)),
            int(np.clip((bx + bw) * W, 1, W)),
            int(np.clip((by + bh) * H, 1, H)),
        ), None

    head = detect_character_head(frame, casc, prev_head=prev_head)

    # Foreground motion mask from relative optical flow magnitude
    med = float(np.median(rel_mag))
    mad = float(np.median(np.abs(rel_mag - med))) * 1.4826
    thr = max(0.85, med + max(0.9, 1.8 * mad))
    mask = (rel_mag > thr).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    if head is not None:
        hx, hy, hw, hh = head
        # Medium/close-up waist-up shot: head is large enough that feet are anatomically off-screen
        if hh >= 0.18 * H and (hy + 5.0 * hh) >= 1.15 * H:
            box = (
                max(0, int(hx - 1.8 * hw)),
                max(0, int(hy - 0.2 * hh)),
                min(W, int(hx + 2.8 * hw)),
                H,
            )
            return box, head

        # Full/wide body search envelope around the head (exclude unrelated dust at frame edges)
        env_x0 = max(0, int(hx - 2.4 * hw))
        env_x1 = min(W, int(hx + 3.2 * hw))
        env_y0 = max(0, int(hy - 0.3 * hh))
        env_y1 = min(int(0.95 * H), int(hy + 4.6 * hh))

        sub_mask = mask[env_y0:env_y1, env_x0:env_x1]
        # Pick the motion connected component closest to the torso center below the head
        tx, ty = (hx + hw * 0.5) - env_x0, (hy + 1.8 * hh) - env_y0
        num_s, _, st_s, ct_s = cv2.connectedComponentsWithStats(sub_mask)
        best_c = None
        best_sc = -1.0
        for i in range(1, num_s):
            sx, sy, sw, sh, sarea = st_s[i]
            if sarea < 40:
                continue
            d = np.hypot(ct_s[i][0] - tx, ct_s[i][1] - ty)
            sc = float(sarea) / (1.0 + d / max(10.0, float(hh)))
            if sc > best_sc:
                best_sc = sc
                best_c = (sx, sy, sw, sh)
        if best_c is not None:
            sx, sy, sw, sh = best_c
            mx0 = min(hx - int(0.6 * hw), env_x0 + sx)
            mx1 = max(hx + int(1.6 * hw), env_x0 + sx + sw)
            my0 = min(hy, env_y0 + sy)
            my1 = max(hy + int(2.6 * hh), env_y0 + sy + sh)
            box = (
                int(np.clip(mx0, 0, W - 2)),
                int(np.clip(my0, 0, H - 2)),
                int(np.clip(mx1, mx0 + 16, W)),
                int(np.clip(my1, my0 + 24, int(0.95 * H))),
            )
        else:
            box = (
                max(0, int(hx - 1.3 * hw)),
                max(0, int(hy - 0.2 * hh)),
                min(W, int(hx + 2.3 * hw)),
                min(int(0.95 * H), int(hy + 4.4 * hh)),
            )
        if prev_box is not None and prev_box[3] < H - 2:
            a = 0.65
            box = tuple(int(round(a * b + (1 - a) * p)) for b, p in zip(box, prev_box))
        return box, head

    # Fallback when no face is visible (e.g. synthetic runner or wide silhouette):
    # pick the largest coherent moving foreground blob
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cands = []
    min_area = 0.006 * W * H
    max_area = 0.72 * W * H
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area or w < 14 or h < 20:
            continue
        cx, cy = x + w * 0.5, y + h * 0.5
        center_w = 1.0 - 0.30 * (abs(cx / W - 0.5) + abs(cy / H - 0.5))
        score = float(area) * center_w
        if prev_box is not None:
            px0, py0, px1, py1 = prev_box
            ix0, iy0 = max(x, px0), max(y, py0)
            ix1, iy1 = min(x + w, px1), min(y + h, py1)
            inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = w * h + (px1 - px0) * (py1 - py0) - inter + 1e-6
            score *= (0.70 + 1.30 * (inter / union))
        cands.append((score, (int(x), int(y), int(x + w), int(y + h))))

    if cands:
        cands.sort(key=lambda t: t[0], reverse=True)
        box = cands[0][1]
        if prev_box is not None:
            a = 0.65
            box = tuple(int(round(a * b + (1 - a) * p)) for b, p in zip(box, prev_box))
        return box, None

    if prev_box is not None:
        return prev_box, prev_head
    return (int(0.25 * W), int(0.20 * H), int(0.75 * W), int(0.85 * H)), None


def measure_ground_support(frame, flow, bbox, ground_y_norm=None):
    """Score (0..1) whether a coherent, continuous horizontal ground/ledge plane exists directly under the feet."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = bbox
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)

    # Narrow contact band right around foot bottom
    band_top = max(0, y1 - max(4, int(0.05 * ch)))
    band_bot = min(H, y1 + max(14, int(0.18 * ch)))
    bx0 = max(0, x0 - int(0.20 * cw))
    bx1 = min(W, x1 + int(0.20 * cw))
    if band_bot - band_top < 6 or bx1 - bx0 < 16:
        return 0.0, (bx0, band_top, bx1, band_bot)

    roi = frame[band_top:band_bot, bx0:bx1]
    rw = roi.shape[1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # 1. Continuous near-horizontal line segments (HoughLinesP) right under the feet
    edges = cv2.Canny(gray, 55, 140)
    min_len = max(14, int(0.26 * rw))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=max(12, min_len // 2), minLineLength=min_len, maxLineGap=6)
    horiz_span = 0.0
    if lines is not None:
        col_mask = np.zeros(rw, dtype=np.uint8)
        for seg in lines.reshape(-1, 4):
            lx0, ly0, lx1, ly1 = seg
            ang = abs(np.degrees(np.arctan2(ly1 - ly0, lx1 - lx0)))
            if ang <= 16.0 or ang >= 164.0:
                col_mask[min(lx0, lx1) : max(lx0, lx1) + 1] = 1
        horiz_span = float(col_mask.mean())

    # 2. Horizontal vs vertical edge dominance (rejects vertical pillars / chaotic diagonal debris)
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    h_e = float(((np.abs(gy) > 25.0) & (np.abs(gy) > 1.6 * np.abs(gx))).sum())
    v_e = float(((np.abs(gx) > 25.0) & (np.abs(gx) > 1.6 * np.abs(gy))).sum())
    horiz_dom = h_e / (h_e + v_e + 1e-5)

    # 3. Planar optical-flow coherence in the ground band (solid floor moves uniformly; empty air/debris is noisy)
    gf = flow[band_top:band_bot, bx0:bx1]
    if gf.size:
        g_med_x, g_med_y = float(np.median(gf[:, :, 0])), float(np.median(gf[:, :, 1]))
        g_dev = float(np.median(np.hypot(gf[:, :, 0] - g_med_x, gf[:, :, 1] - g_med_y)))
        flow_coh = float(np.clip(1.0 - g_dev / 4.5, 0.25, 1.0))
    else:
        flow_coh = 0.5

    # 4. Optional declared ground_y alignment
    foot_y_norm = y1 / float(H)
    if ground_y_norm is not None:
        align = float(np.clip(1.0 - abs(foot_y_norm - ground_y_norm) / 0.12, 0.0, 1.0))
    else:
        align = 1.0

    # A real ground plane needs actual horizontal line continuity (horiz_span) AND horizontal dominance
    score = (0.68 * horiz_span + 0.32 * horiz_dom * (0.25 + 0.75 * horiz_span)) * flow_coh * align
    return float(np.clip(score, 0.0, 1.0)), (bx0, band_top, bx1, band_bot)


def runs_of(frames, step, min_samples=2):
    out = []
    for f in frames:
        if out and f - out[-1][1] <= step * 2:
            out[-1][1] = f
            out[-1][2] += 1
        else:
            out.append([f, f, 1])
    return [(a, b) for a, b, k in out if k >= min_samples]


def draw_arrow(img, origin, vec, color, scale=4.0, label=None):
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

        # Subject bbox (cyan)
        x0, y0, x1, y1 = r["bbox"]
        cv2.rectangle(tile, (int(x0 * sx), int(y0 * sy)), (int(x1 * sx), int(y1 * sy)), (255, 220, 0), 1)

        # Foot zone (yellow)
        fx0, fy0, fx1, fy1 = r["foot_box"]
        cv2.rectangle(tile, (int(fx0 * sx), int(fy0 * sy)), (int(fx1 * sx), int(fy1 * sy)), (0, 255, 255), 2)

        # Under-foot ground zone (green if supported else red)
        gx0, gy0, gx1, gy1 = r["ground_box"]
        gcol = (0, 220, 80) if r["ground_support"] >= TH["ground_support_min"] else (0, 50, 255)
        cv2.rectangle(tile, (int(gx0 * sx), int(gy0 * sy)), (int(gx1 * sx), int(gy1 * sy)), gcol, 2)

        # Flow vectors: green = ground flow, magenta = foot flow
        fcx = int(((fx0 + fx1) * 0.5) * sx)
        fcy = int(((fy0 + fy1) * 0.5) * sy)
        gcx = int(((gx0 + gx1) * 0.5) * sx)
        gcy = int(min(th - 12, ((gy0 + gy1) * 0.5) * sy))
        draw_arrow(tile, (gcx, gcy), r["ground_flow"], (0, 255, 80), scale=4.5, label="gnd")
        draw_arrow(tile, (fcx, fcy), r["foot_flow"], (255, 0, 255), scale=4.5, label="foot")

        v = r["verdict"]
        bcol = (0, 160, 0) if v in ("PASS", "OFFSCREEN") else (0, 0, 220)
        cv2.rectangle(tile, (0, 0), (tw, 26), (18, 18, 18), -1)
        cv2.rectangle(tile, (0, 0), (8, 26), bcol, -1)
        txt = f"f{r['frame']} ({r['frame']/fps:.2f}s) {v} | gnd={r['ground_support']:.2f} leg={r['leg_activity']:.1f} sld={r['slide_ratio']:.2f}"
        cv2.putText(tile, txt[:60], (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (255, 255, 255), 1, cv2.LINE_AA)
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
    leg = f"check_locomotion [{mode}] | Cyan: subject  Yellow: foot zone  Green/Red: ground support  Green arrow: ground flow  Magenta arrow: foot flow"
    cv2.putText(bar, leg, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.imwrite(out_png, np.vstack([sheet, bar]))


def analyse_video(video_path, mode, per_second=8, fixed_box=None, ground_y=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    step = max(1, int(round(fps / max(1, per_second))))

    w_proc = 480
    casc = load_cascade()
    prev_gray = None
    prev_box = None
    prev_head = None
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
            continue

        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.1, 0)
        bg_vx, bg_vy = estimate_bg_flow(flow)
        rel_vx = flow[:, :, 0] - bg_vx
        rel_vy = flow[:, :, 1] - bg_vy
        rel_mag = np.hypot(rel_vx, rel_vy)

        bbox, head = detect_subject_bbox(im, rel_mag, casc, prev_box=prev_box, prev_head=prev_head, fixed_box=fixed_box)
        prev_box = bbox
        if head is not None:
            prev_head = head
        x0, y0, x1, y1 = bbox
        cw, ch = max(2, x1 - x0), max(2, y1 - y0)

        ly0 = y0 + int(0.60 * ch)
        fy0 = y0 + int(0.80 * ch)
        foot_box = (x0, fy0, x1, y1)

        leg_rel = rel_mag[ly0:y1, x0:x1]
        leg_activity = float(np.percentile(leg_rel, 80)) if leg_rel.size else 0.0

        mid_x = (x0 + x1) // 2
        left_leg = rel_vx[ly0:y1, x0:mid_x]
        right_leg = rel_vx[ly0:y1, mid_x:x1]
        left_vy = rel_vy[ly0:y1, x0:mid_x]
        right_vy = rel_vy[ly0:y1, mid_x:x1]
        lr_diff = 0.0
        if left_leg.size and right_leg.size:
            lr_diff = float(
                abs(np.median(left_leg) - np.median(right_leg))
                + abs(np.median(left_vy) - np.median(right_vy))
            )
        leg_vx_med = float(np.median(rel_vx[ly0:y1, x0:x1])) if leg_rel.size else 0.0

        ground_support, ground_box = measure_ground_support(im, flow, bbox, ground_y_norm=ground_y)
        gx0, gy0, gx1, gy1 = ground_box
        g_flow_patch = flow[gy0:gy1, gx0:gx1]
        if g_flow_patch.size:
            g_vx = float(np.median(g_flow_patch[:, :, 0]))
            g_vy = float(np.median(g_flow_patch[:, :, 1]))
        else:
            g_vx, g_vy = bg_vx, bg_vy

        f_flow_patch = flow[fy0:y1, x0:x1]
        if f_flow_patch.size:
            diff_mat = np.hypot(f_flow_patch[:, :, 0] - g_vx, f_flow_patch[:, :, 1] - g_vy)
            planted_err = float(np.percentile(diff_mat, 25))
            f_vx = float(np.median(f_flow_patch[:, :, 0]))
            f_vy = float(np.median(f_flow_patch[:, :, 1]))
        else:
            planted_err = 0.0
            f_vx, f_vy = g_vx, g_vy

        g_speed = float(np.hypot(g_vx, g_vy))
        slide_ratio = planted_err / (g_speed + TH["slide_floor"])
        offscreen = (y1 / float(h_proc)) >= TH["offscreen_y"]

        rows.append({
            "frame": int(f),
            "time_s": round(f / fps, 3),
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

    if len(rows) >= 4:
        vx_series = np.array([r["leg_vx_med"] for r in rows], dtype=np.float32)
        vx_centered = vx_series - np.median(vx_series)
        zc = int(np.sum(np.diff(np.sign(vx_centered)) != 0))
        zc_rate = zc / max(1.0, len(rows) - 1)
    else:
        zc_rate = 0.0

    for r in rows:
        cycle_score = float(np.clip(
            0.45 * min(1.0, r["lr_diff"] / 2.2)
            + 0.35 * min(1.0, r["leg_activity"] / 3.0)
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
    ap.add_argument("--bbox", default=None, help="optional normalized subject box x,y,w,h (0..1)")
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

    metrics = {
        "sampled_frames": len(rows),
        "evaluated_frames": len(eval_rows),
        "offscreen_frames": len(rows) - len(eval_rows),
        "failing_frames": bad_count,
        "failing_frac": round(bad_frac, 3),
        "mean_ground_support": round(float(np.mean([r["ground_support"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_leg_activity": round(float(np.mean([r["leg_activity"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_leg_cycle": round(float(np.mean([r["leg_cycle"] for r in eval_rows])) if eval_rows else 0.0, 3),
        "mean_slide_ratio": round(float(np.mean([r["slide_ratio"] for r in eval_rows])) if eval_rows else 0.0, 3),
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
        f"# check_locomotion ({a.mode}): {overall.upper()}",
        f"`{a.video}` ({total} frames @ {fps:.2f} fps) | failing {bad_count}/{len(eval_rows)} evaluated samples ({bad_frac:.0%})",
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

    print(f"CHECK_LOCOMOTION {overall.upper()}: {len(items)} range(s) ({bad_count}/{len(eval_rows)} samples) -> {a.out}.json")
    return {"pass": 0, "fail": 1, "review": 2}[overall]


if __name__ == "__main__":
    sys.exit(main())
