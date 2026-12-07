#!/usr/bin/env python3
"""Composite screen content (a tall chat image, or a video) onto a phone in a static
top-down plate, with scroll curves and timed screen states. All times are clip-relative.

Screen detection: threshold the lit (white) screen (> --threshold), largest contour,
minAreaRect corners, averaged over all frames and LOCKED to that average (per-frame
tracking jitters). The content quad is shrunk (--shrink, 0.95) toward its centre, the
mask is eroded and Gaussian-feathered so no dark seam or white rim shows. Frames are
upscaled (--upscale, 2) and cropped to the output size centred on the phone.
Dark-screen states use a slightly larger quad (1.06 x 1.035) that follows a quadratic fit
of the per-frame screen box, so the white plate never peeks out around a black screen even
if the plate slowly zooms.

Spec (JSON) example:
{"plate": "phone_topdown.mp4", "frames": 360, "plate_start": 0,
 "content": "chat_tall.png", "layout": "chat_tall.layout.json",
 "scroll": [{"at": 0, "hold": 0},
            {"at": 1.0, "ease_const": {"speed": 53.3, "ease": 1.0}},
            {"at": 7.0, "swipe": {"to": 453, "dur": 2.0, "k": 4.0}}],
 "states": [{"from": 0, "to": 4, "mode": "dark"}, {"from": 4, "mode": "on"},
            {"from": 21, "to": 22, "mode": "dim"}],
 "overlays": [{"image": "chat_tall_react_0.png", "x": 302, "y": 210, "from": 10, "space": "content"}],
 "typing": [{"x": 24, "y": 420, "on": [[14, 15], [16, 19]]}],
 "fade_out": {"from": 17, "to": 20}}
scroll entries: hold (offset px), ease_const (smoothstep-like quadratic ease-in over
`ease` s, then constant `speed` px/s, no deceleration), swipe (human flick: fast attack,
exponential ease-out over `dur` s, k = decay steepness; positive offset = content moves up,
a smaller `to` scrolls back to older messages).
states: dark (black reflective screen), on (instant), dim (content fades to dark over
the interval, then stays dark). Overlays: PNG with alpha, 'content' space scrolls with the
chat, 'screen' space is fixed. Instead of "content" you may give "content_video" (a
screen-sized video, e.g. a call animation) — it is used as-is (no scroll).

Example: composite_screen.py spec.json -o phone.mp4
"""
import argparse, json, math, os, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import read_frames, Writer
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("spec"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--fps", type=float, default=24); ap.add_argument("--threshold", type=int, default=180)
ap.add_argument("--shrink", type=float, default=0.95); ap.add_argument("--upscale", type=float, default=2)
ap.add_argument("--size", default="848x480"); ap.add_argument("--screen-size", default="360x760")
a = ap.parse_args(); S = json.load(open(a.spec)); B = os.path.dirname(os.path.abspath(a.spec))
P = lambda p: p if os.path.isabs(p) else os.path.join(B, p)
OW, OH = map(int, a.size.split("x")); SW, SH = map(int, a.screen_size.split("x")); fps = a.fps
fr = read_frames(P(S["plate"])); L = len(fr); N = S["frames"]; st0 = S.get("plate_start", 0)
def bgi(j):
    k = (j + st0) % (2 * (L - 1)); return k if k < L else 2 * (L - 1) - k   # ping-pong
def quad(f):
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); _, m = cv2.threshold(g, a.threshold, 255, 0)
    c = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    p = cv2.boxPoints(cv2.minAreaRect(c)); s = p.sum(1); d = np.diff(p, axis=1).ravel()
    return np.float32([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]]), cv2.boundingRect(c)
Q = [quad(f) for f in fr]; U = a.upscale
q0 = np.mean([q for q, _ in Q], 0) * U if S.get("quad", "auto") == "auto" else np.float32(S["quad"]) * U
c0 = q0.mean(0); BW, BH = int(fr[0].shape[1] * U), int(fr[0].shape[0] * U)
SRC = np.float32([[0, 0], [SW, 0], [SW, SH], [0, SH]])
def mk_mask(Mx, erode, feather):
    m = cv2.warpPerspective(np.full((SH, SW), 255, np.uint8), Mx, (BW, BH))
    if erode: m = cv2.erode(m, np.ones((erode, erode), np.uint8))
    return cv2.GaussianBlur(m, (feather, feather), 0)[..., None] / 255.0
M = cv2.getPerspectiveTransform(SRC, c0 + (q0 - c0) * a.shrink); MASK = mk_mask(M, 5, 9)
boxes = np.float32([b for _, b in Q]); ix = np.arange(L)
FIT = np.stack([np.polyval(np.polyfit(ix, boxes[:, k], 2), ix) for k in range(4)], 1)
_dark_cache = {}
def dark_geom(k):
    if k not in _dark_cache:
        x, y, w, h = FIT[k]; qq = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) * U; cc = qq.mean(0)
        Mk = cv2.getPerspectiveTransform(SRC, cc + (qq - cc) * np.float32([1.06, 1.035])); _dark_cache[k] = (Mk, mk_mask(Mk, 0, 7))
    return _dark_cache[k]
yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
sh = 10 + 10 * np.exp(-((xx / SW * 0.8 + yy / SH * 0.6 - 0.75) / 0.18) ** 2) + 3 * (1 - yy / SH)
DARK = np.dstack([sh, sh, sh * 1.15]).clip(0, 255).astype(np.uint8)
x0 = int(np.clip(c0[0] - OW / 2, 0, BW - OW)); y0 = int(np.clip(c0[1] - OH / 2, 0, BH - OH))
# content
tall = cv2.imread(P(S["content"])) if "content" in S else None
cv = read_frames(P(S["content_video"]), (SW, SH)) if "content_video" in S else None
def offset_at(t):
    off = 0.0; sc = sorted(S.get("scroll", [{"at": 0, "hold": 0}]), key=lambda e: e["at"])
    for i, e in enumerate(sc):
        nxt = sc[i + 1]["at"] if i + 1 < len(sc) else 1e9
        tt = min(t, nxt) - e["at"]
        if tt < 0: break
        if "hold" in e: off = e["hold"] if e["hold"] is not None else off
        elif "ease_const" in e:
            v = e["ease_const"]["speed"]; ea = e["ease_const"].get("ease", 1.0)
            off = off + (v * tt * tt / (2 * ea) if tt < ea else v * (tt - ea / 2))
        elif "swipe" in e:
            sw = e["swipe"]; dur = sw.get("dur", 2.0); k = sw.get("k", 4.0); u = min(tt, dur); start = off
            off = start + (sw["to"] - start) * (1 - math.exp(-k * u)) / (1 - math.exp(-k * dur))
        if t < nxt: break
    return off
def state_at(t):
    m, a0, a1 = "on", 0, 0
    for s in S.get("states", []):
        if t >= s["from"]: m, a0, a1 = s["mode"], s["from"], s.get("to", s["from"])
    if m == "dim": return "dim", min(1.0, (t - a0) / max(a1 - a0, 1e-6))
    return m, 0.0
OV = [dict(o, img=cv2.imread(P(o["image"]), cv2.IMREAD_UNCHANGED)) for o in S.get("overlays", [])]
def paste(dst, img, x, y):
    h, w = img.shape[:2]; x, y = int(round(x)), int(round(y))
    xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if xa >= xb or ya >= yb: return
    s = img[ya - y:yb - y, xa - x:xb - x].astype(np.float32); al = s[..., 3:4] / 255 if s.shape[2] == 4 else 1.0
    dst[ya:yb, xa:xb] = dst[ya:yb, xa:xb] * (1 - al) + s[..., :3] * al
def typing(scr, x, y, t):
    cv2.rectangle(scr, (0, 0), (0, 0), 0)  # no-op keeps signature simple
    tmp = np.zeros((52 * 4, 96 * 4, 4), np.uint8); col = (224, 217, 214, 255)
    cv2.rectangle(tmp, (104, 0), (96 * 4 - 105, 207), col, -1); cv2.circle(tmp, (104, 104), 103, col, -1); cv2.circle(tmp, (96 * 4 - 105, 104), 103, col, -1)
    for k in range(3):
        ph = max(math.sin(2 * math.pi * t * 1.4 - k * 0.9), 0); g = int(135 - 60 * ph)
        cv2.circle(tmp, (int((22 + k * 24) * 4), int((26 - 4 * ph) * 4)), 28, (g, g, g, 255), -1, cv2.LINE_AA)
    paste(scr, cv2.resize(tmp, (96, 52), interpolation=cv2.INTER_AREA), x, y)
W = Writer(a.out, OW, OH, fps)
for j in range(N):
    t = j / fps; k = bgi(j); mode, dimv = state_at(t)
    if mode == "dark": scr = DARK.astype(np.float32)
    else:
        if cv is not None: scr = cv[j % len(cv)].astype(np.float32)
        else:
            off = float(np.clip(offset_at(t), 0, tall.shape[0] - SH - 1)); oi = int(off); fa = off - oi
            s = tall[oi:oi + SH + 1].astype(np.float32); scr = s[:SH] * (1 - fa) + s[1:SH + 1] * fa
        for o in OV:
            if o.get("from", -1) <= t < o.get("to", 1e9):
                paste(scr, o["img"], o["x"], o["y"] - (offset_at(t) if o.get("space", "content") == "content" and tall is not None else 0))
        for ty in S.get("typing", []):
            if any(p0 <= t < p1 for p0, p1 in ty["on"]): typing(scr, ty["x"], ty["y"] - (offset_at(t) if ty.get("space") == "content" else 0), t)
        if mode == "dim": scr = scr * (1 - dimv) + DARK * dimv
    use_dark = mode == "dark" or (mode == "dim" and dimv >= 0.5) or S.get("dark_quad_always", False)
    Mx, mk = dark_geom(k) if use_dark else (M, MASK)
    big = cv2.resize(fr[k], (BW, BH), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    warp = cv2.warpPerspective(np.clip(scr, 0, 255).astype(np.uint8), Mx, (BW, BH), borderMode=cv2.BORDER_REPLICATE)
    o = (big * (1 - mk) + warp * mk)[y0:y0 + OH, x0:x0 + OW]
    fo = S.get("fade_out")
    if fo and t + 1 / fps > fo["from"]: o = o * max(0.0, 1 - (t + 1 / fps - fo["from"]) / (fo["to"] - fo["from"]))
    W.write(np.clip(o, 0, 255))
print(f"{a.out}: {W.close()} frames; screen quad (plate px) {np.round(q0 / U, 1).tolist()}")
