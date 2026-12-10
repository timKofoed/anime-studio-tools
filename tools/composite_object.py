#!/usr/bin/env python3
"""Composite a moving object (projectile, thrown weapon, magic shot) onto a shot along a planned path.

Steps, all driven by the path JSON (objpath.py, examples/object_path_example.json):
 1. remove   - erase the model's own copy of the object on the frames in spec.remove
               (LaMa per frame, OpenCV Telea, or pixels from a clean donor frame) so it is not seen twice
 2. object   - procedural: the sprite moved/rotated along the path with sub-frame motion blur and a streak
               layer:      keyed RGBA frames (key_object.py on a generated chroma clip), retimed onto the move
 3. write the composite, the cleaned base (for frame-difference checks) and the object layer (for
    check_path_motion.py --layer)

    python composite_object.py path.json --base shot.mp4 --out comp.mp4 \
        --clean-out base_clean.mp4 --layer-out layer/ --report comp.json
    python composite_object.py path.json --base shot.mp4 --out comp_gen.mp4 \
        --layer keyed/ --layer-range 3:13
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
from mvlib import Writer, read_frames  # noqa: E402


def removal_mask(rm, w, h):
    m = np.zeros((h, w), np.uint8)
    pts = np.array(rm["polyline"], np.int32)
    cv2.polylines(m, [pts], False, 255, int(rm.get("width_px", 30)))
    for poly in rm.get("polygons", []):
        cv2.fillPoly(m, [np.array(poly, np.int32)], 255)
    return m


def remove_object(frames, rm, lama_path):
    h, w = frames[0].shape[:2]
    mask = removal_mask(rm, w, h)
    f0, f1 = rm["frames"]
    method = rm.get("method", "lama")
    model = None
    if method == "lama":
        if not lama_path or not os.path.isfile(lama_path):
            print("LaMa weight not found; falling back to telea", file=sys.stderr)
            method = "telea"
        else:
            import torch
            from PIL import Image
            from clean_plate import inpaint
            dev = torch.device("cpu")
            model = torch.jit.load(lama_path, map_location=dev).eval()
    out = list(frames)
    for i in range(f0, min(f1, len(frames) - 1) + 1):
        f = frames[i]
        if method == "donor":
            d = frames[int(rm["donor_frame"])]
            g = f.copy()
            g[mask > 0] = d[mask > 0]
        elif method == "telea":
            g = cv2.inpaint(f, mask, 5, cv2.INPAINT_TELEA)
        else:
            rgb = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            res = cv2.cvtColor(np.array(inpaint(rgb, mask, model, dev)), cv2.COLOR_RGB2BGR)
            g = f.copy()
            g[mask > 0] = res[mask > 0]
        # feather the seam
        soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (9, 9), 0)[..., None]
        out[i] = (g * soft + f * (1 - soft)).astype(np.uint8)
    return out, mask


def procedural_layers(spec, sprite, anchor, w, h):
    path, pl = objpath.plan(spec)
    blur = spec.get("blur", {})
    n_s, shutter = int(blur.get("samples", 8)), float(blur.get("shutter", 0.5))
    st = spec.get("streak")
    obj = spec["object"]
    prev_s = 0.0 if not spec["timing"].get("first_frame_at_start", True) else pl[0]["s"]
    half = sprite.shape[1] / 2.0
    layers = {}
    for k, p in enumerate(pl):
        acc = np.zeros((h, w, 4), np.float32)
        s_now = p["s"]
        for j in range(n_s):
            u = 1.0 - shutter * (1.0 - (j + 1) / n_s)  # samples spread over the last `shutter` of the frame
            s = prev_s + (s_now - prev_s) * u
            q, ang = path.at(s)
            if obj.get("orient", "tangent") == "tangent":
                ang += float(obj.get("angle_offset_deg", 0))
            else:
                ang = p["angle"]
            acc += objpath.place(sprite, anchor, (q[0], q[1]), ang, (w, h))
        acc /= n_s
        if st and s_now > prev_s:
            q, ang = path.at(s_now)
            t = np.radians(ang)
            dvec = np.array([np.cos(t), np.sin(t)])
            tail = q - dvec * half
            step = path.length * (s_now - prev_s)
            length = step * float(st.get("length_frames", 1.0))
            col = st.get("color", [235, 235, 235])
            sl = np.zeros((h, w), np.float32)
            n_seg = 12
            for i in range(n_seg):
                a0 = tail - dvec * length * i / n_seg
                a1 = tail - dvec * length * (i + 1) / n_seg
                cv2.line(sl, tuple(map(int, a0)), tuple(map(int, a1)), float(1 - i / n_seg), int(st.get("width_px", 2)),
                         cv2.LINE_AA)
            sa = sl * float(st.get("opacity", 0.5))
            streak = np.dstack([sa * (col[2] / 255), sa * (col[1] / 255), sa * (col[0] / 255), sa])
            acc = acc + streak * (1 - acc[..., 3:4])  # streak behind the object
        layers[p["frame"]] = acc
        prev_s = s_now
    return layers


def keyed_layers(spec, layer_dir, rng, w, h):
    files = sorted(glob.glob(os.path.join(layer_dir, "frame_*.png")))
    a, b = rng if rng else (0, len(files) - 1)
    t = spec["timing"]
    n = int(t["frames"])
    layers = {}
    for k in range(n):
        src = round(a + (b - a) * (k / (n - 1) if n > 1 else 0))
        im = cv2.imread(files[src], cv2.IMREAD_UNCHANGED)
        im = cv2.resize(im, (w, h)) if (im.shape[1], im.shape[0]) != (w, h) else im
        f = im.astype(np.float32) / 255.0
        f[..., :3] *= f[..., 3:4]
        layers[int(t["start_frame"]) + k] = f
    return layers


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--base", required=True, help="the shot (canvas size); frame 0 = shot frame 0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", help="keyed RGBA frames instead of the procedural sprite")
    ap.add_argument("--layer-range", help="a:b source frames of the move inside --layer (retimed onto timing.frames)")
    ap.add_argument("--clean-out", help="write the base after object removal (reference for frame-difference checks)")
    ap.add_argument("--layer-out", help="write the object layer as RGBA frames, one per shot frame")
    ap.add_argument("--report", help="JSON report (removed frames, object frames)")
    ap.add_argument("--lama", default=os.path.join(os.environ.get("ANIME_STUDIO", ""), "models", "big-lama.pt"))
    ap.add_argument("--grade", type=float, default=1.0, help="multiply object saturation (e.g. 0.3 for a desaturated shot)")
    ap.add_argument("--crf", type=int, default=16)
    a = ap.parse_args()

    spec = objpath.load_spec(a.spec)
    base_dir = os.path.dirname(os.path.abspath(a.spec))
    w, h = spec["canvas"]
    frames = read_frames(a.base, size=(w, h))
    report = dict(frames=len(frames))
    if spec.get("remove"):
        frames, _ = remove_object(frames, spec["remove"], a.lama)
        report["removed_frames"] = spec["remove"]["frames"]
    if a.clean_out:
        wr = Writer(a.clean_out, w, h, spec["fps"], crf=a.crf)
        for f in frames:
            wr.write(f)
        wr.close()
    if a.layer:
        rng = [int(v) for v in a.layer_range.split(":")] if a.layer_range else None
        layers = keyed_layers(spec, a.layer, rng, w, h)
    else:
        sprite, anchor = objpath.load_sprite(spec, base_dir)
        layers = procedural_layers(spec, sprite, anchor, w, h)
    if a.layer_out:
        os.makedirs(a.layer_out, exist_ok=True)
    wr = Writer(a.out, w, h, spec["fps"], crf=a.crf)
    for i, f in enumerate(frames):
        L = layers.get(i)
        if L is not None:
            col = L[..., :3] * 255
            if a.grade != 1.0:
                al = np.maximum(L[..., 3:4], 1e-4)
                straight = col / al
                grey = straight.mean(axis=2, keepdims=True)
                col = (grey + (straight - grey) * a.grade) * al
            f = np.clip(col + f.astype(np.float32) * (1 - L[..., 3:4]), 0, 255).astype(np.uint8)
        wr.write(f)
        if a.layer_out:
            if L is None:
                rgba = np.zeros((h, w, 4), np.uint8)
            else:
                al = L[..., 3:4]
                rgba = np.dstack([np.clip(L[..., :3] / np.maximum(al, 1e-4) * 255, 0, 255), al * 255]).astype(np.uint8)
            cv2.imwrite(os.path.join(a.layer_out, f"frame_{i:04d}.png"), rgba)
    wr.close()
    report["object_frames"] = sorted(layers)
    if a.report:
        with open(a.report, "w") as fo:
            json.dump(report, fo, indent=1)
    print(f"composite -> {a.out}; object on frames {min(layers)}..{max(layers)}. "
          f"Next: check_path_motion.py and check_composite.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
