#!/usr/bin/env python3
"""Render a guide image for a moving object from a path JSON (see objpath.py / examples/object_path_example.json).

Draws the object at its start, the planned path (dashed, with a tick per frame) and an end mark.
The guide is for a human or as a REFERENCE image for GenerateVideo; for the video's first and
last frames use the clean variants (no drawings), which keyframe the object without the guide lines.

    python path_guide.py path.json --plate plate.png --out guide.png           # on the shot's first frame
    python path_guide.py path.json --chroma 0,255,0 --out guide_green.png \
        --clean-start start_green.png --clean-end end_green.png --plan plan.json
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import objpath  # noqa: E402


def over(bg_bgr, layer):
    a = layer[..., 3:4]
    return np.clip(layer[..., :3] * 255 + bg_bgr.astype(np.float32) * (1 - a), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("--out", required=True, help="guide PNG")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--plate", help="background image (the shot's first real frame)")
    g.add_argument("--chroma", default="0,255,0", help="flat background colour R,G,B (default green)")
    ap.add_argument("--clean-start", help="also write the object at its start on the same background, no drawings")
    ap.add_argument("--clean-end", help="also write the object at the end mark, no drawings")
    ap.add_argument("--plan", help="write the per-frame plan (frame, x, y, angle) as JSON")
    ap.add_argument("--line", default="255,40,40", help="path colour R,G,B")
    a = ap.parse_args()

    spec = objpath.load_spec(a.spec)
    base = os.path.dirname(os.path.abspath(a.spec))
    w, h = spec["canvas"]
    if a.plate:
        bg = cv2.resize(cv2.imread(a.plate), (w, h))
    else:
        r, gg, b = [int(v) for v in a.chroma.split(",")]
        bg = np.zeros((h, w, 3), np.uint8)
        bg[:] = (b, gg, r)
    path, pl = objpath.plan(spec)
    sprite, anchor = objpath.load_sprite(spec, base)
    p0, a0 = path.at(0.0)  # the object's rest pose at the path start (before the first moving frame)
    if spec["object"].get("orient", "tangent") != "tangent":
        a0 = pl[0]["angle"]
    else:
        a0 += float(spec["object"].get("angle_offset_deg", 0))
    start = over(bg, objpath.place(sprite, anchor, (p0[0], p0[1]), a0, (w, h)))
    guide = start.copy()
    lr, lg, lb = [int(v) for v in a.line.split(",")]
    col = (lb, lg, lr)
    pts = path.polyline(400)
    for i in range(0, len(pts) - 1, 2):
        cv2.line(guide, tuple(map(int, pts[i])), tuple(map(int, pts[i + 1])), col, 3, cv2.LINE_AA)
    for p in pl:
        cv2.circle(guide, (int(p["x"]), int(p["y"])), 4, col, -1, cv2.LINE_AA)
    ex, ey = [int(v) for v in objpath.end_mark(spec, path)]
    exc, eyc = min(max(ex, 20), w - 20), min(max(ey, 20), h - 20)  # keep the mark visible
    cv2.drawMarker(guide, (exc, eyc), col, cv2.MARKER_TILTED_CROSS, 40, 4, cv2.LINE_AA)
    cv2.circle(guide, (exc, eyc), 26, col, 3, cv2.LINE_AA)
    cv2.imwrite(a.out, guide)
    if a.clean_start:
        cv2.imwrite(a.clean_start, start)
    if a.clean_end:
        last = pl[-1]
        cv2.imwrite(a.clean_end, over(bg, objpath.place(sprite, anchor, (last["x"], last["y"]), last["angle"], (w, h))))
    if a.plan:
        with open(a.plan, "w") as f:
            json.dump(dict(path_length_px=path.length, end_mark=[ex, ey], frames=pl), f, indent=1)
    print(f"guide -> {a.out}; path {path.length:.0f} px over {len(pl)} frames "
          f"(about {path.length / len(pl):.0f} px/frame), frames {pl[0]['frame']}..{pl[-1]['frame']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
