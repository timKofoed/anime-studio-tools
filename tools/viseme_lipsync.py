#!/usr/bin/env python3
"""Viseme lip-sync: give a generated dialogue clip a mouth shape per sound (closed, N, A, I, U, E, O).

Cues come from Rhubarb Lip Sync (Preston Blair letters A-H + X), mapped onto the anime "aiueo + n + closed"
set. The mouths are "plates": edits of ONE real frame of this clip in which only the mouth was changed
(GenerateImage with the face crop as reference), so line art and colour match.

Only a TIGHT mouth ellipse is ever changed: the jaw, chin and nose outlines always stay the clip's own.
Per frame: (1) the face is tracked from the reference frame (LK points + ECC affine, mouth masked out), then the
transforms are smoothed over time; (2) the clip's own mouth pixels inside the ellipse are inpainted with skin;
(3) only the plate's mouth pixels (lines, interior, teeth) are pasted with a 1 px soft edge. When tracking
confidence is low the original frame is held unchanged (no fades). In silence, a closed original mouth is kept.
After rendering, `check` runs automatically and writes the list of failing frames (see below).

  1) crop   viseme_lipsync.py crop --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --out plates/ref_face.png
  2) edit   ref_face.png seven times with GenerateImage -> plates/M N A I U E O (.jpg/.png/.webp)
  3) cues   rhubarb -q -f json --extendedShapes GHX -d line.txt -o line_cues.json lines/L01.wav
  4) render viseme_lipsync.py render --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --plates plates \
                --cues line_cues.json --audio-offset 0.46 --frames 244 --out shots_vis/S02.mp4
            -> shots_vis/S02.mp4, shots_vis/S02_vis.json (per-frame transforms) and shots_vis/S02_align.json (check)
  5) check  viseme_lipsync.py check --clip shots/S02.mp4 --comp shots_vis/S02.mp4 --frame 5 --box 370,70,320,320 \
                --plates plates --out shots_vis/S02_align.json        (exit 1 = fail)
The output has no audio; place the WAV at --audio-offset in the shot (scene.json voice.offset) as before.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import probe, Writer

# Rhubarb (Preston Blair / Hanna-Barbera letters) -> anime plate
#  A closed M/B/P   B slightly open teeth (K S T EE)  C open (EH AE)  D wide open (AA)
#  E rounded (AO ER)  F puckered (OO W)  G F/V  H L  X idle
DEFAULT_MAP = {"A": "M", "B": "N", "C": "E", "D": "A", "E": "O", "F": "U", "G": "I", "H": "E", "X": "rest"}
FALLBACK = {"N": "I", "M": "rest", "I": "E", "E": "A", "U": "O", "O": "A", "A": "E"}
PLATES = ["M", "N", "A", "I", "U", "E", "O"]

def box_arg(s):
    x, y, w, h = [int(v) for v in s.split(",")]
    if w != h: sys.exit("--box must be square (w == h)")
    return x, y, w

def read_frame(path, idx):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, f = cap.read(); cap.release()
    if not ok: sys.exit(f"cannot read frame {idx} of {path}")
    return f

def gray(a): return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)

def ecc(template, img, warp, mask=None, iters=60):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        r, warp = cv2.findTransformECC(template, img, warp.copy(), cv2.MOTION_AFFINE, crit, mask, 5)
        return warp, True, float(r)
    except cv2.error:
        return warp, False, 0.0

def skin_of(img, ring):
    return np.median(img[ring > 0].reshape(-1, 3), 0).astype(np.float32)

def skin_bg(img, k):
    """Skin without line art or mouth: grey closing (fills dark/red features with the surrounding skin)."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.GaussianBlur(cv2.morphologyEx(img, cv2.MORPH_CLOSE, ker), (0, 0), k / 6)

def nonskin(img, bg, thr=30):
    d = np.abs(img.astype(np.float32) - bg.astype(np.float32)).max(2)
    return (cv2.GaussianBlur(d, (0, 0), .7) > thr).astype(np.uint8)

def fill_holes(m):
    out = m.copy(); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cs, -1, 1, -1); return out

def load_plates(d, size):
    out = {}
    for name in PLATES:
        hits = [p for p in sorted(glob.glob(os.path.join(d, name + ".*"))) if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
        if hits: out[name] = cv2.resize(cv2.imread(hits[0]), (size, size), interpolation=cv2.INTER_AREA)
    return out

class Model:
    """Reference crop, registered plates, the tight mouth ellipse and per-plate mouth alpha (box coords)."""
    def __init__(self, clip, frame, box, plates_dir):
        x, y, w = box_arg(box); self.x, self.y, self.w = x, y, w
        self.ref = read_frame(clip, frame)[y:y + w, x:x + w].copy()
        raw = load_plates(plates_dir, w)
        if not raw: sys.exit("no plates found in " + plates_dir)
        g0 = gray(self.ref); reg, diffs = {}, []
        lower = np.zeros(g0.shape, np.uint8); lower[int(.45 * w):int(.9 * w), int(.25 * w):int(.75 * w)] = 1
        for k, p in raw.items():
            wp, _, _ = ecc(g0, gray(p), np.eye(2, 3, dtype=np.float32), None, 80)
            r = cv2.warpAffine(p, wp, (w, w), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            reg[k] = r
            d = np.abs(r.astype(np.int16) - self.ref.astype(np.int16)).max(2)
            diffs.append((cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.5) > 28).astype(np.uint8) * lower)
        u = np.max(diffs, 0); n, lab, st, cen = cv2.connectedComponentsWithStats(u)
        if n < 2: sys.exit("plates do not differ from the reference around the mouth; check the edits")
        cx, cy = cen[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))]
        reg["rest"] = self.ref
        # mouth components: non-skin blobs near the mouth centre that fit in a small window (rejects jaw line, nose)
        win = (.17 * w, .12 * w); rad = .085 * w
        self.bgk = max(9, int(.15 * w)) | 1
        self.mouth = {}; boxes = []
        for k, im in reg.items():
            ns = nonskin(im, skin_bg(im, self.bgk))
            n, lab, st, cen2 = cv2.connectedComponentsWithStats(ns)
            keep = np.zeros_like(ns)
            for i in range(1, n):
                bx, by, bw, bh, ar = st[i]
                if ar < 4 or abs(cen2[i][0] - cx) > rad or abs(cen2[i][1] - cy) > rad * .9: continue
                if bw > 2 * win[0] or bh > 2 * win[1]: continue
                keep[lab == i] = 1; boxes.append((bx, by, bx + bw, by + bh))
            self.mouth[k] = fill_holes(keep)
        # anchor every plate's mouth to the reference mouth: same x centre, upper lip near the closed line,
        # and never taller than ~60% of the mouth-to-chin gap (the generator often drops the whole jaw)
        def bb(mm):
            ys, xs = np.nonzero(mm)
            if not len(xs): return None
            c = (xs.min() + xs.max()) / 2; mid = np.abs(xs - c) <= max(2, .2 * (xs.max() - xs.min()))
            return (xs.min(), ys[mid].min(), xs.max() + 1, ys.max() + 1)   # top = upper lip at the centre
        rb = bb(self.mouth["rest"]) or (int(cx) - 10, int(cy) - 2, int(cx) + 10, int(cy) + 2)
        rcx, rtop = (rb[0] + rb[2]) / 2, rb[1]
        g = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY).astype(np.float32)
        col = g[:, int(rcx) - 3:int(rcx) + 4].mean(1); skin_g = np.median(g[rb[3] + 3:rb[3] + 12, int(rcx) - 10:int(rcx) + 10])
        below = [yy for yy in range(rb[3] + int(.04 * w), w) if col[yy] < skin_g - 45]
        self.chin_y = below[0] if below else int(.9 * w)
        hmax = .6 * (self.chin_y - rtop); self.anchor = {}
        for k in list(reg):
            if k == "rest": continue
            b = bb(self.mouth[k])
            if b is None: continue
            hk = b[3] - b[1]; sk = min(1.0, hmax / max(hk, 1)); top_t = rtop - .12 * hk * sk
            T = np.float32([[sk, 0, rcx - sk * (b[0] + b[2]) / 2], [0, sk, top_t - sk * b[1]]])
            reg[k] = cv2.warpAffine(reg[k], T, (w, w), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            self.mouth[k] = (cv2.warpAffine(self.mouth[k].astype(np.float32), T, (w, w)) > .5).astype(np.uint8)
            self.anchor[k] = [round(float(v), 2) for v in T.ravel()]
        boxes = [bb(mm) for mm in self.mouth.values() if bb(mm) is not None]
        b = np.array(boxes); m = max(3, int(.015 * w))
        x0, y0, x1, y1 = b[:, 0].min() - m, b[:, 1].min() - m, b[:, 2].max() + m, b[:, 3].max() + m
        # search/paste ellipse: wide enough for the clip's own open mouths, from just above the lip line
        # down to just above the chin outline (the jaw and chin are never touched)
        y0 = min(y0, rtop) - int(.05 * w); y1 = self.chin_y - int(.025 * w)
        self.ell = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 * 1.15, (y1 - y0) / 2)
        ex, ey, ea, eb = self.ell
        self.E = np.zeros((w, w), np.uint8); cv2.ellipse(self.E, (int(ex), int(ey)), (int(ea), int(eb)), 0, 0, 360, 1, -1)
        self.alpha = {}
        for k in reg:      # mouth pixels + a 1 px skin margin, soft 1 px edge, clipped to the ellipse
            a = cv2.dilate(self.mouth[k], np.ones((3, 3), np.uint8)).astype(np.float32)
            self.alpha[k] = np.clip(cv2.GaussianBlur(a, (0, 0), .8) * 1.4, 0, 1) * self.E
        self.bg = {k: skin_bg(v, self.bgk).astype(np.float32) for k, v in reg.items()}
        def depth(k):     # how much darker than the skin the mouth's darkest lines are
            L = cv2.cvtColor(reg[k], cv2.COLOR_BGR2GRAY).astype(np.float32); B = cv2.cvtColor(self.bg[k].astype(np.uint8), cv2.COLOR_BGR2GRAY)
            d = (B - L)[self.mouth[k] > 0]; return float(np.percentile(d, 90)) if d.size else 0.0
        ref_d = depth("rest"); self.line_gain = {}
        for k in list(reg):    # downscaled thin plate lines read paler than the clip's ink: restore the contrast
            g_ = float(np.clip(ref_d / max(depth(k), 1.0), 1.0, 1.8)) if k != "rest" else 1.0
            if g_ > 1.0:
                im = reg[k].astype(np.float32); bgk = self.bg[k]; mm = (self.mouth[k] > 0)[..., None]
                reg[k] = np.where(mm, np.clip(bgk - (bgk - im) * g_, 0, 255), im).astype(np.uint8)
            self.line_gain[k] = round(g_, 2)
        self.reg = reg
        self.ref_mouth_area = int(self.mouth["rest"].sum())
        self.dropped = []
        for k in [k for k in reg if k in ("M", "N")]:   # a closed/near-closed plate whose line was not drawn clearly
            if self.mouth[k].sum() < .6 * self.ref_mouth_area: self.dropped.append(k); del reg[k]
        if self.dropped: print(f"note: plates {self.dropped} have too faint a mouth line; using fallbacks", file=sys.stderr)
        ys, xs = np.nonzero(self.mouth["rest"]); self.ref_mouth_c = (float(xs.mean()), float(ys.mean())) if len(xs) else (ex, ey)
        self.plate_c = {}
        for k, mm in self.mouth.items():
            ys, xs = np.nonzero(mm); self.plate_c[k] = (float(xs.mean()), float(ys.mean())) if len(xs) else (ex, ey)
        # tracking masks: whole face minus a dilated ellipse (render) / upper face only (check, independent)
        self.track_mask = (1 - cv2.dilate(self.E, np.ones((15, 15), np.uint8))).astype(np.uint8)
        # checker mask: the face AROUND the mouth (nose, cheeks, sides of the jaw) minus the ellipse, chin excluded.
        # That is what the eye uses to judge whether a mouth sits on the face.
        big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(.45 * w) | 1, int(.35 * w) | 1))
        self.upper_mask = (cv2.dilate(self.E, big) * (1 - cv2.dilate(self.E, np.ones((11, 11), np.uint8)))).astype(np.uint8)
        self.upper_mask[int(ey + .3 * eb):] = 0     # not the chin: the clip's jaw drops when ITS mouth opens

def track(clip, N, M, use_lk=True, mask=None):
    """Return per-frame 2x3 warps (box -> frame) and ECC correlation."""
    info = probe(clip); H, W = info["height"], info["width"]; w = M.w
    mask = M.track_mask if mask is None else mask
    g0 = gray(M.ref); warp = np.array([[1, 0, M.x], [0, 1, M.y]], np.float32)
    p_ref = cv2.goodFeaturesToTrack(cv2.cvtColor(M.ref, cv2.COLOR_BGR2GRAY), 200, .01, max(3, w // 40), mask=mask)
    p_ref = p_ref.reshape(-1, 2) if p_ref is not None else np.zeros((0, 2), np.float32)
    cur = cv2.transform(p_ref[None], warp)[0]; alive = np.ones(len(p_ref), bool); prev = None
    corners = np.float32([[0, 0], [w, 0], [0, w], [w, w]]); cap = cv2.VideoCapture(clip); warps, ccs = [], []; last = None
    for i in range(N):
        ok, f = cap.read()
        if not ok: f = last
        last = f; g8 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY); guess = warp
        if use_lk and prev is not None and alive.sum() >= 8:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g8, cur.astype(np.float32), None, winSize=(21, 21), maxLevel=3)
            alive &= st.ravel() > 0; cur = nxt.reshape(-1, 2)
            if alive.sum() >= 8:
                Mx, _ = cv2.estimateAffinePartial2D(p_ref[alive], cur[alive], ransacReprojThreshold=2.0)
                if Mx is not None: guess = Mx.astype(np.float32)
        prev = g8
        c = cv2.transform(corners[None], guess)[0]; m = int(.2 * w)
        rx, ry = max(0, int(c[:, 0].min()) - m), max(0, int(c[:, 1].min()) - m)
        rx2, ry2 = min(W, int(c[:, 0].max()) + m), min(H, int(c[:, 1].max()) + m)
        loc = guess.copy(); loc[0, 2] -= rx; loc[1, 2] -= ry
        im = cv2.warpAffine(mask, loc, (rx2 - rx, ry2 - ry), flags=cv2.INTER_NEAREST)
        nw, okk, cc = ecc(g0, g8[ry:ry2, rx:rx2].astype(np.float32), loc, im)
        sc = np.sqrt(abs(np.linalg.det(nw[:, :2]))) if okk else 0
        if okk and .5 < sc < 2: nw[0, 2] += rx; nw[1, 2] += ry; warp = nw
        else: warp, cc = guess, 0.0
        if use_lk and alive.sum() < .5 * len(p_ref): cur = cv2.transform(p_ref[None], warp)[0]; alive[:] = True
        warps.append(warp.copy()); ccs.append(cc)
    cap.release()
    return np.array(warps), np.array(ccs)

def smooth(warps, ccs, min_cc, sigma):
    """Gaussian-smooth the 6 affine parameters over time within runs of confident frames (removes jitter)."""
    out = warps.copy(); good = ccs >= min_cc; n = len(warps); i = 0
    r = max(1, int(3 * sigma)); k = np.exp(-.5 * (np.arange(-r, r + 1) / max(sigma, 1e-3)) ** 2)
    while i < n:
        if not good[i]: i += 1; continue
        j = i
        while j < n and good[j]: j += 1
        seg = warps[i:j].reshape(j - i, 6)
        for t in range(j - i):
            lo, hi = max(0, t - r), min(j - i, t + r + 1); kk = k[lo - t + r:hi - t + r]
            out[i + t] = (seg[lo:hi] * kk[:, None]).sum(0).reshape(2, 3) / kk.sum()
        i = j
    return out

def schedule(cues, n, fps, off, cmap, lead, min_hold):
    shapes = ["rest"] * n
    for c in cues:
        a = int(round((c["start"] + off) * fps)) - lead; b = int(round((c["end"] + off) * fps)) - lead
        for i in range(max(0, a), min(n, b)): shapes[i] = cmap.get(c["value"], "rest")
    i = 0; out = shapes[:]
    while i < n:
        j = i
        while j < n and shapes[j] == shapes[i]: j += 1
        if j - i < min_hold and i > 0: out[i:j] = [out[i - 1]] * (j - i)
        i = j
    return out

def frame_masks(M, A, W, H):
    E = cv2.warpAffine(M.E, A, (W, H), flags=cv2.INTER_NEAREST)
    k = max(5, int(.035 * M.w * np.sqrt(abs(np.linalg.det(A[:, :2]))))) | 1
    ring = cv2.dilate(E, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - E
    return E, ring

def split_mouth(ns, E):
    """Non-skin blobs: ones lying (>=85%) inside the ellipse are mouth; ones that continue outside it are face
    outlines (jaw, chin, hair) and are protected (dilated 2 px) from both the inpaint and the paste."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ns)
    inside = np.bincount(lab.ravel(), weights=E.ravel().astype(np.float64), minlength=n)
    keep = np.zeros(n, bool); prot = np.zeros(n, bool)
    for i in range(1, n):
        f = inside[i] / max(st[i, cv2.CC_STAT_AREA], 1)
        if f >= .85: keep[i] = True
        elif f > 0: prot[i] = True
    own = fill_holes(keep[lab].astype(np.uint8)) * E
    protect = cv2.dilate(prot[lab].astype(np.uint8), np.ones((5, 5), np.uint8))
    return own * (1 - protect), protect

def roi_of(E, m, W, H):
    ys, xs = np.nonzero(E)
    return max(0, xs.min() - m), max(0, ys.min() - m), min(W, xs.max() + m + 1), min(H, ys.max() + m + 1)

def cmd_crop(a):
    x, y, w = box_arg(a.box); f = read_frame(a.clip, a.frame)
    cv2.imwrite(a.out, cv2.resize(f[y:y + w, x:x + w], (a.size, a.size), interpolation=cv2.INTER_LANCZOS4)); print(a.out)

def cmd_render(a):
    info = probe(a.clip); fps = round(info["fps"]); N = a.frames or info["frames"]; H, W = info["height"], info["width"]
    M = Model(a.clip, a.frame, a.box, a.plates)
    cmap = dict(DEFAULT_MAP)
    if a.map: cmap.update(json.loads(a.map) if a.map.strip().startswith("{") else json.load(open(a.map)))
    for k, v in list(cmap.items()):
        for _ in range(8):
            if v in M.reg: break
            v = FALLBACK.get(v, "rest")
        cmap[k] = v if v in M.reg else "rest"
    cues = json.load(open(a.cues))["mouthCues"] if a.cues else []
    shapes = schedule(cues, N, fps, a.audio_offset, cmap, a.lead, a.min_hold)
    warps, ccs = track(a.clip, N, M)
    sw = smooth(warps, ccs, a.min_cc, a.smooth)
    cap = cv2.VideoCapture(a.clip); wr = Writer(a.out, W, H, fps, a.crf); modes = []; last = None
    for i in range(N):
        ok, f = cap.read()
        if not ok: f = last
        last = f; A = sw[i]; s = shapes[i]
        if ccs[i] < a.min_cc: wr.write(f); modes.append("hold"); continue      # low confidence: original frame
        E, _ = frame_masks(M, A, W, H); sc = np.sqrt(abs(np.linalg.det(A[:, :2])))
        x0, y0, x1, y1 = roi_of(E, int(M.bgk * sc), W, H)
        fc = f[y0:y1, x0:x1]; bgf = skin_bg(fc, max(9, int(M.bgk * sc)) | 1).astype(np.float32); Ec = E[y0:y1, x0:x1]
        sk = np.median(bgf[Ec > 0].reshape(-1, 3), 0)
        Ec = Ec * (np.abs(bgf - sk).max(2) < 40)              # only where the underlying surface is skin (no jaw/hair)
        own, protect = split_mouth(nonskin(fc, bgf), Ec)
        Ec = Ec * (1 - protect)                                # outlines that continue outside (jaw, chin, hair)
        if s == "rest" and own.sum() <= 1.6 * M.ref_mouth_area * sc * sc:
            wr.write(f); modes.append("keep"); continue                       # silent and already closed
        hole = (cv2.dilate(own, np.ones((5, 5), np.uint8)) * Ec).astype(np.uint8)
        # clip's own mouth -> skin, filled from the surrounding skin (a closing would keep bright teeth as a halo)
        base = (cv2.inpaint(fc, hole, 5, cv2.INPAINT_TELEA) if hole.any() else fc).astype(np.float32)
        Ac = A.copy(); Ac[0, 2] -= x0; Ac[1, 2] -= y0; sz = (x1 - x0, y1 - y0)
        pt = cv2.warpAffine(M.reg[s], Ac, sz, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        pb = cv2.warpAffine(M.bg[s], Ac, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.warpAffine(M.alpha[s], Ac, sz, flags=cv2.INTER_LINEAR)[..., None] * Ec[..., None]
        pt = np.clip(pt * np.clip(bgf / (pb + 1e-3), .8, 1.25), 0, 255)       # plate shading -> this frame's skin
        o = f.copy(); o[y0:y1, x0:x1] = np.clip(base * (1 - al) + pt * al, 0, 255).astype(np.uint8)
        wr.write(o); modes.append(s)
    wr.close(); cap.release()
    dbg = a.debug or os.path.splitext(a.out)[0] + "_vis.json"
    rep = {"clip": a.clip, "out": a.out, "frames": N, "fps": fps, "audio_offset": a.audio_offset, "box": a.box,
           "ref_frame": a.frame, "ellipse_in_box": [round(float(v), 1) for v in M.ell], "chin_y_in_box": int(M.chin_y), "plate_anchor": M.anchor, "line_gain": M.line_gain, "dropped_plates": M.dropped, "plates": sorted(k for k in M.reg if k != "rest"),
           "map": cmap, "hold_frames": modes.count("hold"), "modes": modes,
           "ecc_cc": [round(float(c), 3) for c in ccs], "warps": [[round(float(v), 3) for v in w.ravel()] for w in sw]}
    json.dump(rep, open(dbg, "w"))
    print(json.dumps({"out": a.out, "frames": N, "hold_frames": rep["hold_frames"], "ellipse_in_box": rep["ellipse_in_box"]}))
    if not a.no_check:
        chk = os.path.splitext(a.out)[0] + "_align.json"
        cmd = [sys.executable, os.path.abspath(__file__), "check", "--clip", a.clip, "--comp", a.out, "--frame", str(a.frame),
               "--box", a.box, "--plates", a.plates, "--debug", dbg, "--out", chk]
        sys.exit(subprocess.run(cmd).returncode)

def ranges(frames, fps):
    out = []
    for f in frames:
        if out and f == out[-1][1] + 1: out[-1][1] = f
        else: out.append([f, f])
    return [{"frames": [s, e], "time_s": [round(s / fps, 3), round((e + 1) / fps, 3)]} for s, e in out]

def cmd_check(a):
    """Per-frame alignment check of a composite against its original clip. Independent tracker (upper face only)."""
    info = probe(a.clip); fps = round(info["fps"]); H, W = info["height"], info["width"]
    ci = probe(a.comp); N = ci["frames"]
    M = Model(a.clip, a.frame, a.box, a.plates)
    warps, ccs = track(a.clip, N, M, use_lk=False, mask=M.upper_mask)   # own mask: lower-face ring, no LK
    warps = smooth(warps, ccs, a.check_min_cc, 1.0)   # the face moves smoothly; a paste glitch stays a spike
    modes = json.load(open(a.debug))["modes"] if a.debug and os.path.exists(a.debug) else None
    co, cc_ = cv2.VideoCapture(a.clip), cv2.VideoCapture(a.comp); rows = []; fails = {}; prev_off = None; last = None
    for i in range(N):
        ok1, f = co.read(); ok2, g = cc_.read()
        if not ok1: f = last
        last = f
        if not ok2: break
        A = warps[i]; sc = float(np.sqrt(abs(np.linalg.det(A[:, :2]))))
        E, ring = frame_masks(M, A, W, H)
        tol = max(3, int(round(a.tol_px * sc))) | 1
        Ed = cv2.dilate(E, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1)))
        changed = (np.abs(f.astype(np.int16) - g.astype(np.int16)).max(2) > a.diff_thr).astype(np.uint8)
        outside = int((changed * (1 - Ed)).sum())
        # line-art damage outside the mouth ellipse: edges added or removed (1 px tolerance)
        x0, y0 = max(0, int(A[0, 2]) - 10), max(0, int(A[1, 2]) - 10)
        x1, y1 = min(W, int(A[0, 2] + M.w * sc) + 10), min(H, int(A[1, 2] + M.w * sc) + 10)
        ef = cv2.Canny(f[y0:y1, x0:x1], 60, 140); eg = cv2.Canny(g[y0:y1, x0:x1], 60, 140)
        k3 = np.ones((3, 3), np.uint8); out_m = (1 - Ed[y0:y1, x0:x1]).astype(bool)
        ch = cv2.dilate(changed[y0:y1, x0:x1], k3) > 0
        edge = int(((eg > 0) & (cv2.dilate(ef, k3) == 0) & out_m & ch).sum() + ((ef > 0) & (cv2.dilate(eg, k3) == 0) & out_m & ch).sum())
        # the composite's mouth: where does it sit relative to where the face says it should be?
        rx0, ry0, rx1, ry1 = roi_of(E, int(M.bgk * sc), W, H); gc = g[ry0:ry1, rx0:rx1]
        ns = np.zeros((H, W), np.uint8)
        bgc = skin_bg(gc, max(9, int(M.bgk * sc)) | 1).astype(np.float32); Ec = E[ry0:ry1, rx0:rx1]
        Ec = Ec * (np.abs(bgc - np.median(bgc[Ec > 0].reshape(-1, 3), 0)).max(2) < 40)
        own_c, prot_c = split_mouth(nonskin(gc, bgc), Ec)
        ns[ry0:ry1, rx0:rx1] = own_c
        # an outline crossing the ellipse must be identical to the original (no smeared jaw / chin)
        jaw_changed = int((changed[ry0:ry1, rx0:rx1] * prot_c * Ec).sum())
        Er = cv2.erode(E, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))); border = int((ns * (E - Er)).sum())
        changed_in = int((changed * E).sum())
        r = {"frame": i, "t": round(i / fps, 3), "track_cc": round(float(ccs[i]), 3), "outside_px": outside, "edge_px": edge,
             "outline_changed_px": jaw_changed,
             "border_px": border, "mode": modes[i] if modes and i < len(modes) else None}
        reasons = []
        if ccs[i] < a.check_min_cc: reasons.append("check_tracking_lost")
        if outside > a.max_outside * sc * sc: reasons.append("changed_outside_mouth")
        if jaw_changed > a.max_outside * sc: reasons.append("face_outline_changed")
        if edge > a.max_edge * sc: reasons.append("line_art_damaged")
        if border > a.max_border * sc and changed_in > 0: reasons.append("mouth_touches_mask_edge")
        if changed_in > 0 and ns.any():
            ys, xs = np.nonzero(ns); c = np.array([xs.mean(), ys.mean()])
            st = r["mode"] if r["mode"] in M.plate_c else "rest"
            exp = cv2.transform(np.float32([[M.plate_c[st]]]), A)[0, 0]
            off = c - exp; r["mouth_offset_px"] = round(float(np.hypot(*off)), 2)
            if r["mouth_offset_px"] > a.max_offset * sc: reasons.append("mouth_off_centre")
            if prev_off is not None and modes and i > 0 and modes[i] == modes[i - 1] and np.hypot(*(off - prev_off)) > a.max_jump * sc:
                reasons.append("mouth_jumped")
            prev_off = off
        else: prev_off = None
        if modes and i > 0 and (modes[i] == "hold") != (modes[i - 1] == "hold"): reasons.append("hold_switch_pop")
        r["reasons"] = reasons; rows.append(r)
        for x in reasons: fails.setdefault(x, []).append(i)
    bad = sorted({r["frame"] for r in rows if r["reasons"]})
    rep = {"comp": a.comp, "clip": a.clip, "frames": len(rows), "fps": fps, "verdict": "pass" if len(bad) <= a.allow else "fail",
           "failing_frames": bad, "failing_ranges": ranges(bad, fps),
           "by_reason": {k: {"count": len(v), "ranges": ranges(v, fps)} for k, v in fails.items()},
           "thresholds": {"diff_thr": a.diff_thr, "tol_px": a.tol_px, "max_outside_px": a.max_outside, "max_edge_px": a.max_edge,
                          "max_border_px": a.max_border, "max_offset_px": a.max_offset, "max_jump_px": a.max_jump,
                          "min_cc": a.min_cc, "allow": a.allow, "note": "px thresholds are at the box's scale; scaled by face zoom"},
           "per_frame": rows}
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({"verdict": rep["verdict"], "failing": len(bad), "ranges": [r["time_s"] for r in rep["failing_ranges"]][:12],
                      "by_reason": {k: v["count"] for k, v in rep["by_reason"].items()}, "out": a.out}))
    sys.exit(0 if rep["verdict"] == "pass" else 1)

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
sp = ap.add_subparsers(dest="cmd", required=True)
c = sp.add_parser("crop"); c.add_argument("--clip", required=True); c.add_argument("--frame", type=int, default=0)
c.add_argument("--box", required=True); c.add_argument("--out", required=True); c.add_argument("--size", type=int, default=1024)
for name in ("render", "check"):
    p = sp.add_parser(name)
    p.add_argument("--clip", required=True, help="the ORIGINAL generated clip"); p.add_argument("--frame", type=int, default=0)
    p.add_argument("--box", required=True); p.add_argument("--plates", required=True); p.add_argument("--out", required=True)
    p.add_argument("--debug", help="render: per-frame JSON (default <out>_vis.json); check: read modes from it")
    p.add_argument("--min-cc", type=float, default=.75, help="ECC correlation below which the original frame is held")
r = sp.choices["render"]
r.add_argument("--cues", help="Rhubarb JSON (mouthCues)")
r.add_argument("--audio-offset", type=float, default=0.0, help="seconds into the shot where the voice WAV starts")
r.add_argument("--frames", type=int, help="output length (default: clip length)")
r.add_argument("--map", help="JSON (or file) overriding the Rhubarb->plate map, e.g. '{\"B\":\"I\"}'")
r.add_argument("--lead", type=int, default=1, help="show each mouth this many frames before its sound")
r.add_argument("--min-hold", type=int, default=2, help="shortest mouth in frames (2 = animating on twos)")
r.add_argument("--smooth", type=float, default=2.0, help="temporal smoothing of the face transform (sigma, frames)")
r.add_argument("--crf", type=int, default=14); r.add_argument("--no-check", action="store_true")
k = sp.choices["check"]
k.add_argument("--comp", required=True, help="the composite to check")
k.add_argument("--diff-thr", type=int, default=24, help="pixel change (0-255) that counts as changed")
k.add_argument("--tol-px", type=float, default=5, help="tolerance band around the mouth ellipse")
k.add_argument("--max-outside", type=float, default=15, help="changed px allowed outside the ellipse")
k.add_argument("--max-edge", type=float, default=12, help="line-art px added/removed allowed outside the ellipse")
k.add_argument("--max-border", type=float, default=10, help="mouth-line px allowed on the ellipse edge (cut-off mouth)")
k.add_argument("--max-offset", type=float, default=6.0, help="mouth centre vs tracked face position, px")
k.add_argument("--max-jump", type=float, default=3.0, help="frame-to-frame change of that offset (same shape), px")
k.add_argument("--check-min-cc", type=float, default=.6, help="the checker's own tracker: below this the frame can't be verified")
k.add_argument("--allow", type=int, default=0, help="failing frames tolerated for a pass")
a = ap.parse_args()
{"crop": cmd_crop, "render": cmd_render, "check": cmd_check}[a.cmd](a)
