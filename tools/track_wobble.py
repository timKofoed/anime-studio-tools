#!/usr/bin/env python3
"""Track handheld camera wobble from distant static landmarks, and verify lockstep.

A composited element placed into handheld or walking footage must move with the
camera. This tracks the camera motion of the plate, then checks that the
element follows it.

    # 1. track the camera (exclude close foreground parallax at the bottom)
    python track_wobble.py plate.mp4 --out work/wobble.json --plot work/wobble.png \
        --mask-bottom-frac 0.18 --mask-box 1500,300,1920,1080

    # 2. check an element's screen positions follow the camera
    python track_wobble.py plate.mp4 --track work/wobble.json \
        --verify-lockstep element_positions.json --min-corr 0.95

Tracking: Shi-Tomasi corners on the allowed region, forward-backward
Lucas-Kanade optical flow, then a RANSAC partial affine (translation +
rotation + uniform scale) between consecutive frames, measured at the image
centre. Per frame the JSON stores dx, dy, dtheta, cumulative cum_dx, cum_dy,
cum_theta, inlier counts, reprojection residuals, and the high-frequency
walking-bob component (cumulative motion minus a moving-average trend).

--verify-lockstep reads the element positions JSON: a list of records, or an
object with a "frames"/"positions" list, each with "frame" and screen position
"x"/"y" (or "px"/"py"). Optional world/path coordinates "wx"/"wy" (the planned
smooth motion) are subtracted, so only the camera-induced motion is compared.
Without them the element's own smooth motion is removed by detrending.
Pearson r is computed between the element's frame-to-frame motion and the
tracked camera dx/dy. Exit 0 PASS, 1 FAIL (r below --min-corr), 2 bad input.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np


def parse_box(text: str) -> tuple[int, int, int, int]:
    parts = [int(float(p)) for p in text.replace("x", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(f"box must be x1,y1,x2,y2 (got {text!r})")
    x1, y1, x2, y2 = parts
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def read_gray_frames(path: str) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = []
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"need at least 2 frames in {path}")
    return frames, float(fps)


def build_mask(h: int, w: int, bottom_frac: float, top_frac: float, boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    mask = np.full((h, w), 255, np.uint8)
    if top_frac > 0:
        mask[: int(round(h * top_frac))] = 0
    if bottom_frac > 0:
        mask[h - int(round(h * bottom_frac)) :] = 0
    for x1, y1, x2, y2 in boxes:
        mask[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)] = 0
    return mask


def track(frames: list[np.ndarray], mask: np.ndarray, max_corners: int = 450) -> dict:
    n = len(frames)
    h, w = frames[0].shape
    lk = dict(winSize=(25, 25), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    feat = dict(maxCorners=max_corners, qualityLevel=0.008, minDistance=12, blockSize=7)
    cx, cy = w * 0.5, h * 0.5
    dx, dy, dth, dsc = [0.0], [0.0], [0.0], [1.0]
    inl, tot, res = [0], [0], [0.0]
    fallback = []
    for i in range(1, n):
        prev_g, curr_g = frames[i - 1], frames[i]
        pts0 = cv2.goodFeaturesToTrack(prev_g, mask=mask, **feat)
        if pts0 is None or len(pts0) < 15:
            pts0 = cv2.goodFeaturesToTrack(prev_g, mask=None, **feat)
            fallback.append(i)
        if pts0 is None or len(pts0) < 4:
            dx.append(0.0); dy.append(0.0); dth.append(0.0); dsc.append(1.0)
            inl.append(0); tot.append(0); res.append(99.0)
            continue
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, pts0, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(curr_g, prev_g, pts1, None, **lk)
        fb = np.linalg.norm(pts0 - back, axis=2).reshape(-1)
        good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 1.0)
        if good.sum() < 8:
            good = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < 2.5)
        p0 = pts0[good].reshape(-1, 2) - np.array([cx, cy], np.float32)
        p1 = pts1[good].reshape(-1, 2) - np.array([cx, cy], np.float32)
        M, inlier_mask = (None, None)
        if len(p0) >= 3:
            M, inlier_mask = cv2.estimateAffinePartial2D(
                p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000, confidence=0.995
            )
        if M is not None and inlier_mask is not None:
            ok_in = inlier_mask.reshape(-1).astype(bool)
            a, c, tx, ty = float(M[0, 0]), float(M[1, 0]), float(M[0, 2]), float(M[1, 2])
            pred = p0[ok_in] @ M[:, :2].T + M[:, 2]
            r = np.linalg.norm(pred - p1[ok_in], axis=1)
            dx.append(tx); dy.append(ty); dth.append(math.atan2(c, a)); dsc.append(math.hypot(a, c))
            inl.append(int(ok_in.sum())); tot.append(int(len(p0)))
            res.append(float(np.mean(r)) if len(r) else 99.0)
        else:
            dx.append(0.0); dy.append(0.0); dth.append(0.0); dsc.append(1.0)
            inl.append(0); tot.append(int(len(p0))); res.append(99.0)
    return {
        "dx": np.array(dx), "dy": np.array(dy), "dtheta": np.array(dth), "dscale": np.array(dsc),
        "inliers": np.array(inl), "total_pts": tot, "residual_px": np.array(res), "fallback_frames": fallback,
    }


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) < 3:
        return x.copy()
    win = min(win, len(x) if len(x) % 2 == 1 else len(x) - 1)
    if win % 2 == 0:
        win += 1
    pad = win // 2
    return np.convolve(np.pad(x, pad, mode="edge"), np.ones(win) / win, mode="valid")


def write_plot(path: str, t: np.ndarray, tr: dict, fps: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(t, tr["cum_dy"], label="cum_dy (px)", lw=1.6)
    axes[0].plot(t, np.asarray(tr["cum_dy"]) - np.asarray(tr["bob_dy"]), label="slow trend", ls="--", lw=1.2)
    axes[0].set_ylabel("Y shift (px)"); axes[0].set_title("Camera wobble track (static landmarks)")
    axes[1].plot(t, tr["bob_dy"], label="bob_dy (px)", lw=1.4)
    axes[1].plot(t, tr["bob_dx"], label="bob_dx (px)", lw=1.1, alpha=0.85)
    axes[1].set_ylabel("Bob (px)")
    axes[2].plot(t, tr["cum_dx"], label="cum_dx (px)", lw=1.4)
    ax2 = axes[2].twinx()
    ax2.plot(t, np.degrees(tr["cum_theta"]), label="cum_theta (deg)", color="#9467bd", lw=1.2, alpha=0.8)
    axes[2].set_ylabel("X shift (px)"); ax2.set_ylabel("Roll (deg)")
    axes[3].plot(t[1:], tr["inliers"][1:], label="RANSAC inliers", lw=1.3)
    ax3 = axes[3].twinx()
    ax3.plot(t[1:], tr["residual_px"][1:], label="mean residual (px)", color="#e377c2", lw=1.3)
    axes[3].set_ylabel("Inliers"); ax3.set_ylabel("Residual (px)"); axes[3].set_xlabel("Time (s)")
    for ax in axes:
        ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close(fig)


def load_positions(path: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        for key in ("frames", "positions", "log", "flight_log"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            if "x" in data and "y" in data:
                xs, ys = data["x"], data["y"]
                fr = data.get("frame", list(range(len(xs))))
                data = [{"frame": fr[i], "x": xs[i], "y": ys[i]} for i in range(len(xs))]
            else:
                raise ValueError("positions JSON needs a list of {frame, x, y} records")
    recs = []
    for i, r in enumerate(data):
        if not isinstance(r, dict) or r.get("visible") is False:
            continue
        x = r.get("x", r.get("px"))
        y = r.get("y", r.get("py"))
        if x is None or y is None:
            continue
        rec = {"frame": int(r.get("frame", i)), "x": float(x), "y": float(y)}
        wx, wy = r.get("wx", r.get("world_x")), r.get("wy", r.get("world_y"))
        if wx is not None and wy is not None:
            rec["wx"], rec["wy"] = float(wx), float(wy)
        recs.append(rec)
    if len(recs) < 4:
        raise ValueError("need at least 4 visible element positions")
    return recs


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def verify_lockstep(track_json: dict, positions: list[dict], min_corr: float, detrend_win: int) -> dict:
    tdx = np.array(track_json["dx"], float)
    tdy = np.array(track_json["dy"], float)
    n = len(tdx)
    recs = [r for r in positions if 0 <= r["frame"] < n]
    # consecutive pairs only
    pairs = [(a, b) for a, b in zip(recs, recs[1:]) if b["frame"] == a["frame"] + 1]
    if len(pairs) < 3:
        raise ValueError("need at least 4 consecutive element positions")
    has_world = all("wx" in a for a, _ in pairs) and all("wx" in b for _, b in pairs)
    idx = [b["frame"] for _, b in pairs]
    if has_world:
        ex = np.array([(b["x"] - b["wx"]) - (a["x"] - a["wx"]) for a, b in pairs])
        ey = np.array([(b["y"] - b["wy"]) - (a["y"] - a["wy"]) for a, b in pairs])
        method = "screen minus world/path motion"
    else:
        fx = np.array([a["frame"] for a, _ in pairs] + [pairs[-1][1]["frame"]])
        px = np.array([a["x"] for a, _ in pairs] + [pairs[-1][1]["x"]])
        py = np.array([a["y"] for a, _ in pairs] + [pairs[-1][1]["y"]])
        ex = np.diff(px - moving_average(px, detrend_win))
        ey = np.diff(py - moving_average(py, detrend_win))
        method = f"detrended screen motion (moving average {detrend_win} frames)"
    cx_ = np.array([tdx[k] for k in idx])
    cy_ = np.array([tdy[k] for k in idx])
    if not has_world:
        # compare high-frequency parts of the camera motion with the detrended element motion
        cx_cum = np.cumsum(np.concatenate([[0.0], cx_]))
        cy_cum = np.cumsum(np.concatenate([[0.0], cy_]))
        cx_ = np.diff(cx_cum - moving_average(cx_cum, detrend_win))
        cy_ = np.diff(cy_cum - moving_average(cy_cum, detrend_win))
    rx, ry = pearson(ex, cx_), pearson(ey, cy_)
    cam_x_std, cam_y_std = float(np.std(cx_)), float(np.std(cy_))
    checks = {}
    # an axis whose camera motion is negligible cannot be correlated meaningfully
    checks["dx"] = {"r": round(rx, 5), "camera_std_px": round(cam_x_std, 4), "checked": cam_x_std >= 0.05}
    checks["dy"] = {"r": round(ry, 5), "camera_std_px": round(cam_y_std, 4), "checked": cam_y_std >= 0.05}
    ok = all((not c["checked"]) or c["r"] >= min_corr for c in checks.values())
    if not any(c["checked"] for c in checks.values()):
        ok = False
    return {
        "result": "PASS" if ok else "FAIL",
        "min_corr": min_corr,
        "method": method,
        "pairs": len(pairs),
        "frames": [pairs[0][0]["frame"], pairs[-1][1]["frame"]],
        "r_dx": round(rx, 5),
        "r_dy": round(ry, 5),
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", help="plate video (the original footage)")
    ap.add_argument("--out", help="write the track JSON here (default: print summary only)")
    ap.add_argument("--track", help="reuse an existing track JSON instead of tracking the video")
    ap.add_argument("--plot", help="save a diagnostic plot PNG")
    ap.add_argument("--mask-bottom-frac", type=float, default=0.0, help="exclude this bottom fraction of the frame (close ground, sidewalk)")
    ap.add_argument("--mask-top-frac", type=float, default=0.0, help="exclude this top fraction of the frame (featureless sky)")
    ap.add_argument("--mask-box", action="append", default=[], type=parse_box, help="exclude box x1,y1,x2,y2 (close foreground); repeatable")
    ap.add_argument("--max-corners", type=int, default=450)
    ap.add_argument("--bob-window-s", type=float, default=1.0, help="moving-average window in seconds for the slow trend (default 1.0)")
    ap.add_argument("--verify-lockstep", help="element positions JSON to compare against the camera track")
    ap.add_argument("--min-corr", type=float, default=0.95, help="minimum Pearson r for lockstep (default 0.95)")
    ap.add_argument("--json", help="write the lockstep report here")
    args = ap.parse_args()

    try:
        if args.track:
            with open(args.track) as f:
                tr = json.load(f)
        else:
            if not args.video:
                raise ValueError("give a video or --track track.json")
            frames, fps = read_gray_frames(args.video)
            h, w = frames[0].shape
            mask = build_mask(h, w, args.mask_bottom_frac, args.mask_top_frac, args.mask_box)
            t = track(frames, mask, args.max_corners)
            n = len(frames)
            fps = fps if fps > 0 else 24.0
            cum_dx, cum_dy, cum_th = np.cumsum(t["dx"]), np.cumsum(t["dy"]), np.cumsum(t["dtheta"])
            win = max(3, int(round(args.bob_window_s * fps)) | 1)
            bob_dx = cum_dx - moving_average(cum_dx, win)
            bob_dy = cum_dy - moving_average(cum_dy, win)
            bob_th = cum_th - moving_average(cum_th, win)
            stats = {
                "frames": n, "fps": fps, "width": w, "height": h,
                "min_inliers": int(t["inliers"][1:].min()),
                "median_inliers": float(np.median(t["inliers"][1:])),
                "mean_residual_px": float(np.mean(t["residual_px"][1:])),
                "median_residual_px": float(np.median(t["residual_px"][1:])),
                "max_residual_px": float(np.max(t["residual_px"][1:])),
                "bob_dy_std_px": float(np.std(bob_dy)),
                "bob_dy_ptp_px": float(np.ptp(bob_dy)),
                "fallback_frames": t["fallback_frames"],
            }
            tr = {
                "stats": stats,
                "dx": t["dx"].tolist(), "dy": t["dy"].tolist(),
                "dtheta": t["dtheta"].tolist(), "dscale": t["dscale"].tolist(),
                "cum_dx": cum_dx.tolist(), "cum_dy": cum_dy.tolist(), "cum_theta": cum_th.tolist(),
                "bob_dx": bob_dx.tolist(), "bob_dy": bob_dy.tolist(), "bob_theta": bob_th.tolist(),
                "inliers": t["inliers"].tolist(), "total_pts": t["total_pts"],
                "residual_px": t["residual_px"].tolist(),
            }
            print("track stats:", json.dumps({k: v for k, v in stats.items() if k != "fallback_frames"}))
            if stats["median_inliers"] < 8:
                print("WARNING: few RANSAC inliers; widen the mask or check the footage", file=sys.stderr)
            if args.out:
                os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
                with open(args.out, "w") as f:
                    json.dump(tr, f, indent=2)
                print(f"wrote {args.out}")
            if args.plot:
                write_plot(args.plot, np.arange(n) / fps, tr, fps)
                print(f"wrote {args.plot}")
        if args.verify_lockstep:
            rep = verify_lockstep(tr, load_positions(args.verify_lockstep), args.min_corr,
                                  max(3, int(round(args.bob_window_s * float(tr.get("stats", {}).get("fps", 24.0)))) | 1))
            print(f"lockstep r(dx)={rep['r_dx']:.4f} r(dy)={rep['r_dy']:.4f} (min {args.min_corr}) "
                  f"[{rep['method']}, {rep['pairs']} pairs]: {rep['result']}")
            for axis, c in rep["checks"].items():
                if not c["checked"]:
                    print(f"  {axis}: camera motion negligible (std {c['camera_std_px']} px), not checked")
            if args.json:
                os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
                with open(args.json, "w") as f:
                    json.dump(rep, f, indent=2)
            return 0 if rep["result"] == "PASS" else 1
    except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f"track_wobble: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
