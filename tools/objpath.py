"""Shared path math for the object-compositing tools (path_guide, check_path_motion, composite_object).

A path spec is a small JSON file (see examples/object_path_example.json):
  canvas [w, h], fps
  object  {sprite, anchor [x,y] in sprite px (default centre), length_px (sprite scaled so its width is this),
           orient "tangent"|"fixed"|"spin", angle_offset_deg, spin_deg_per_frame}
  path    {"type": "line", "start": [x,y], "end": [x,y]}
          {"type": "bezier", "points": [[x,y] x4]}                 cubic Bezier, arc-length parametrised
          {"type": "gravity", "start": [x,y], "velocity": [vx,vy], "gravity": g}   px/frame, px/frame^2 (+y = down)
  timing  {start_frame, frames, ease "linear"|"ease_in"|"ease_out"|"ease_in_out", first_frame_at_start bool}
  end_mark [x,y] (default: path end)
Coordinates are canvas pixels of the shot (x right, y down).
"""
import json
import math

import numpy as np


def load_spec(path):
    with open(path) as f:
        spec = json.load(f)
    spec.setdefault("fps", 24)
    spec.setdefault("object", {})
    spec.setdefault("timing", {})
    t = spec["timing"]
    t.setdefault("start_frame", 0)
    t.setdefault("frames", 12)
    t.setdefault("ease", "linear")
    t.setdefault("first_frame_at_start", True)
    return spec


def _ease(u, kind):
    if kind == "ease_in":
        return u * u
    if kind == "ease_out":
        return 1 - (1 - u) ** 2
    if kind == "ease_in_out":
        return 3 * u * u - 2 * u ** 3
    return u


class Path:
    """Position p(s) and tangent angle for s in [0, 1] (s = fraction of arc length, or time for gravity)."""

    def __init__(self, path_spec, frames):
        self.spec = path_spec
        kind = path_spec["type"]
        n = 2001
        ts = np.linspace(0, 1, n)
        if kind == "line":
            a, b = np.array(path_spec["start"], float), np.array(path_spec["end"], float)
            pts = a[None] + ts[:, None] * (b - a)[None]
        elif kind == "bezier":
            p0, p1, p2, p3 = [np.array(p, float) for p in path_spec["points"]]
            t = ts[:, None]
            pts = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t * t * p2 + t ** 3 * p3
        elif kind == "gravity":
            s0, v = np.array(path_spec["start"], float), np.array(path_spec["velocity"], float)
            g = float(path_spec.get("gravity", 0.0))
            tf = ts * max(frames - 1, 1)  # time in frames: gravity keeps real-time spacing
            pts = s0[None] + v[None] * tf[:, None] + np.stack([np.zeros_like(tf), 0.5 * g * tf ** 2], 1)
        else:
            raise ValueError(f"unknown path type {kind}")
        self.kind = kind
        self.pts = pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.cum = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(self.cum[-1])

    def at(self, s):
        """Point and tangent angle (deg) at fraction s. Line/bezier: s is arc length; gravity: s is time."""
        s = float(np.clip(s, 0, 1))
        if self.kind == "gravity":
            i = s * (len(self.pts) - 1)
        else:
            i = np.interp(s * self.length, self.cum, np.arange(len(self.pts)))
        i0 = int(min(math.floor(i), len(self.pts) - 2))
        f = i - i0
        p = self.pts[i0] * (1 - f) + self.pts[i0 + 1] * f
        d = self.pts[i0 + 1] - self.pts[i0]
        return p, math.degrees(math.atan2(d[1], d[0]))

    def project(self, xy):
        """Nearest path fraction (arc length) and distance for a point."""
        d = np.linalg.norm(self.pts - np.array(xy, float)[None], axis=1)
        i = int(np.argmin(d))
        return float(self.cum[i] / max(self.length, 1e-9)), float(d[i])

    def polyline(self, n=200):
        idx = np.linspace(0, len(self.pts) - 1, n).astype(int)
        return self.pts[idx]


def frame_fractions(timing):
    """Path fraction for each frame of the move: list of (shot_frame, s)."""
    n, start = int(timing["frames"]), int(timing["start_frame"])
    out = []
    for k in range(n):
        u = k / (n - 1) if timing.get("first_frame_at_start", True) and n > 1 else (k + 1) / n
        out.append((start + k, _ease(u, timing.get("ease", "linear"))))
    return out


def plan(spec):
    """Per-frame expected anchor position and angle: [{frame, x, y, angle, s}]."""
    path = Path(spec["path"], int(spec["timing"]["frames"]))
    obj = spec["object"]
    res = []
    for k, (fr, s) in enumerate(frame_fractions(spec["timing"])):
        p, ang = path.at(s)
        orient = obj.get("orient", "tangent")
        if orient == "fixed":
            ang = 0.0
        elif orient == "spin":
            ang = float(obj.get("spin_deg_per_frame", 30)) * k
        ang += float(obj.get("angle_offset_deg", 0))
        res.append(dict(frame=fr, x=float(p[0]), y=float(p[1]), angle=ang, s=s))
    return path, res


def end_mark(spec, path):
    if spec.get("end_mark"):
        return [float(v) for v in spec["end_mark"]]
    p, _ = path.at(1.0)
    return [float(p[0]), float(p[1])]


def load_sprite(spec, base_dir="."):
    """Sprite RGBA (float32 0..1, premultiplied) scaled to object.length_px, plus its anchor."""
    import os
    import cv2
    obj = spec["object"]
    p = obj["sprite"]
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(p)
    if im.shape[2] == 3:
        im = np.dstack([im, np.full(im.shape[:2], 255, np.uint8)])
    sc = float(obj["length_px"]) / im.shape[1] if obj.get("length_px") else float(obj.get("scale", 1.0))
    if sc != 1.0:
        im = cv2.resize(im, (max(1, round(im.shape[1] * sc)), max(1, round(im.shape[0] * sc))),
                        interpolation=cv2.INTER_AREA)
    f = im.astype(np.float32) / 255.0
    f[..., :3] *= f[..., 3:4]
    anchor = obj.get("anchor")
    anchor = [anchor[0] * sc, anchor[1] * sc] if anchor else [im.shape[1] / 2, im.shape[0] / 2]
    return f, anchor


def place(sprite, anchor, xy, angle_deg, canvas_wh):
    """Warp a premultiplied RGBA sprite so its anchor sits at xy, rotated by angle (deg, +clockwise on screen)."""
    import cv2
    w, h = canvas_wh
    m = cv2.getRotationMatrix2D((float(anchor[0]), float(anchor[1])), -angle_deg, 1.0)
    m[0, 2] += xy[0] - anchor[0]
    m[1, 2] += xy[1] - anchor[1]
    return cv2.warpAffine(sprite, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
