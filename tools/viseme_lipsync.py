#!/usr/bin/env python3
"""Viseme lip-sync: paste a per-sound mouth (closed, A, I, U, E, O) onto a generated dialogue clip.

Mouth shapes come from Rhubarb Lip Sync cues (Preston Blair set A-H + X) mapped onto the anime
"aiueo + n + closed" set. The mouths are "plates": edits of ONE real frame of this clip in which only the
mouth was changed (GenerateImage with the face crop as reference), so line art and colour match.
Each frame, the face is tracked from that reference frame (OpenCV ECC affine, mouth masked out) and
the plate's mouth area is warped in with a feathered mask and a small colour match.

  1) crop   viseme_lipsync.py crop --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --out plates/ref_face.png
            (box = square around the face, mouth in its lower half; output upscaled to 1024 for editing)
  2) edit   ref_face.png seven times with GenerateImage: "keep pixel-identical, change ONLY the mouth to ..."
            save as plates/M.jpg N.jpg A.jpg I.jpg U.jpg E.jpg O.jpg (any of png/jpg/webp). Missing plates fall back.
  3) cues   rhubarb -f json --extendedShapes GHX -d line.txt -o line_cues.json lines/L01.wav
  4) render viseme_lipsync.py render --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --plates plates \
                --cues line_cues.json --audio-offset 0.46 --frames 244 --out shots_vis/S02.mp4 --debug work/S02_vis.json
The output has no audio; place the WAV at --audio-offset in the shot (scene.json voice.offset) as before.
"""
import argparse, glob, json, os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import probe, Writer

# Rhubarb (Preston Blair / Hanna-Barbera letters) -> anime plate
#  A closed M/B/P   B slightly open teeth (K S T EE)  C open (EH AE)  D wide open (AA)
#  E rounded (AO ER)  F puckered (OO W)  G F/V  H L  X idle
DEFAULT_MAP = {"A": "M", "B": "N", "C": "E", "D": "A", "E": "O", "F": "U", "G": "I", "H": "E", "X": "rest"}
FALLBACK = {"N": "I", "M": "rest", "I": "E", "E": "A", "U": "O", "O": "A", "A": "E"}

def box_arg(s):
    x, y, w, h = [int(v) for v in s.split(",")]; return x, y, w, h

def read_frame(path, idx):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, idx); ok, f = cap.read(); cap.release()
    if not ok: sys.exit(f"cannot read frame {idx} of {path}")
    return f

def ecc(template, img, warp, mask=None, iters=80, cc=False):
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-5)
    try:
        r, warp = cv2.findTransformECC(template, img, warp.copy(), cv2.MOTION_AFFINE, crit, mask, 5)
        return (warp, True, r) if cc else (warp, True)
    except cv2.error:
        return (warp, False, 0.0) if cc else (warp, False)

def gray(a): return cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)

def load_plates(d, size):
    out = {}
    for name in ["M", "N", "A", "I", "U", "E", "O"]:
        hits = [p for p in glob.glob(os.path.join(d, name + ".*")) if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
        if hits: out[name] = cv2.resize(cv2.imread(hits[0]), (size, size), interpolation=cv2.INTER_AREA)
    return out

def mouth_mask(ref, plates, w):
    """Register each plate to the ref crop, return registered plates + soft mouth mask (crop coords)."""
    g0 = gray(ref); reg, diffs = {}, []
    lower = np.zeros(g0.shape, np.uint8); lower[int(.45 * w):int(.9 * w), int(.25 * w):int(.75 * w)] = 1
    for k, p in plates.items():
        wp, _ = ecc(g0, gray(p), np.eye(2, 3, dtype=np.float32))
        r = cv2.warpAffine(p, wp, (w, w), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        reg[k] = r
        d = np.abs(r.astype(np.int16) - ref.astype(np.int16)).max(2)
        d = (cv2.GaussianBlur(d.astype(np.float32), (0, 0), 1.5) > 28).astype(np.uint8) * lower
        diffs.append(d)
    u = np.max(diffs, 0)
    n, lab, st, cen = cv2.connectedComponentsWithStats(u)
    if n < 2: sys.exit("plates do not differ from the reference around the mouth; check the edits")
    big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); cx, cy = cen[big]
    keep = np.zeros_like(u)
    rad = .16 * w
    for i in range(1, n):
        if np.hypot(cen[i][0] - cx, cen[i][1] - cy) < rad: keep[lab == i] = 1
    k = max(3, int(.05 * w)) | 1
    hard = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    soft = cv2.GaussianBlur(hard.astype(np.float32), (0, 0), max(1.0, .012 * w))
    ys, xs = np.nonzero(hard)
    roi = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    return reg, np.clip(soft, 0, 1), hard, roi

def ring_mean(img, hard, w):
    k = max(5, int(.06 * w)) | 1
    ring = cv2.dilate(hard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) - hard
    m = ring > 0
    return img[m].reshape(-1, 3).astype(np.float32).mean(0) + 1e-3

def schedule(cues, n, fps, off, cmap, lead, min_hold):
    shapes = ["rest"] * n
    for c in cues:
        a = int(round((c["start"] + off) * fps)) - lead; b = int(round((c["end"] + off) * fps)) - lead
        for i in range(max(0, a), min(n, b)): shapes[i] = cmap.get(c["value"], "rest")
    # limited-animation holds: a shape shorter than min_hold frames takes the previous shape
    i = 0; out = shapes[:]
    while i < n:
        j = i
        while j < n and shapes[j] == shapes[i]: j += 1
        if j - i < min_hold and i > 0: out[i:j] = [out[i - 1]] * (j - i)
        i = j
    return out

def cmd_crop(a):
    x, y, w, h = box_arg(a.box); f = read_frame(a.clip, a.frame)
    c = cv2.resize(f[y:y + h, x:x + w], (a.size, a.size), interpolation=cv2.INTER_LANCZOS4)
    cv2.imwrite(a.out, c); print(a.out)

def cmd_render(a):
    x, y, w, h = box_arg(a.box)
    if w != h: sys.exit("--box must be square (w == h)")
    info = probe(a.clip); fps = round(info["fps"]); N = a.frames or info["frames"]
    ref = read_frame(a.clip, a.frame)[y:y + h, x:x + w].copy()
    plates = load_plates(a.plates, w)
    if not plates: sys.exit("no plates found in " + a.plates)
    reg, soft, hard, roi = mouth_mask(ref, plates, w)
    reg["rest"] = ref
    cref = ring_mean(ref, hard, w)
    for k in list(reg):          # colour-match each plate to the reference skin around the mouth
        reg[k] = np.clip(reg[k].astype(np.float32) * (cref / ring_mean(reg[k], hard, w)), 0, 255).astype(np.uint8)
    cmap = dict(DEFAULT_MAP)
    if a.map: cmap.update(json.load(open(a.map)))
    for k, v in list(cmap.items()):
        for _ in range(8):
            if v in reg: break
            v = FALLBACK.get(v, "rest")
        if v not in reg: v = "rest"
        cmap[k] = v
    cues = json.load(open(a.cues))["mouthCues"] if a.cues else []
    shapes = schedule(cues, N, fps, a.audio_offset, cmap, a.lead, a.min_hold)
    # tracking template: the face crop with the mouth area masked out. The warp maps box coords to
    # full-frame coords; each frame is searched in a window around the current estimate (follows zooms/pans)
    g0 = gray(ref); tmask = (1 - cv2.dilate(hard, np.ones((9, 9), np.uint8))).astype(np.uint8)
    H, W = info["height"], info["width"]
    warp = np.array([[1, 0, x], [0, 1, y]], np.float32)
    cap = cv2.VideoCapture(a.clip); wr = Writer(a.out, W, H, fps, a.crf); log = []; fails = 0; ccs = []
    p_ref = cv2.goodFeaturesToTrack(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), 200, .01, max(3, w // 40), mask=tmask)
    p_ref = p_ref.reshape(-1, 2) if p_ref is not None else np.zeros((0, 2), np.float32)
    cur = cv2.transform(p_ref[None], warp)[0]; alive = np.ones(len(p_ref), bool); prev = None; aprev = 0.0
    corners = np.float32([[0, 0], [w, 0], [0, w], [w, w]])
    for i in range(N):
        ok, f = cap.read()
        if not ok: f = last
        last = f
        g8 = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        guess = warp
        if prev is not None and alive.sum() >= 8:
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
        reg_g = g8[ry:ry2, rx:rx2].astype(np.float32)
        im = cv2.warpAffine(tmask, loc, (rx2 - rx, ry2 - ry), flags=cv2.INTER_NEAREST)   # mask in input coords
        nw, okk, cc = ecc(g0, reg_g, loc, im, 60, cc=True)
        sc = np.sqrt(abs(np.linalg.det(nw[:, :2]))) if okk else 0
        if okk and .5 < sc < 2 and cc > 0: nw[0, 2] += rx; nw[1, 2] += ry; warp = nw
        else: warp, cc = guess, 0.0; fails += 1
        if alive.sum() < 0.5 * len(p_ref):       # re-seed lost points from the current estimate
            cur = cv2.transform(p_ref[None], warp)[0]; alive[:] = True
        # confidence -> overlay strength: below --min-cc the original frame shows (its own generic mouth)
        tgt = float(np.clip((cc - a.min_cc) / max(1e-3, a.full_cc - a.min_cc), 0, 1))
        alpha_k = aprev + np.clip(tgt - aprev, -.34, .34); aprev = alpha_k; ccs.append(round(float(cc), 3))
        A = warp
        pt = cv2.warpAffine(reg[shapes[i]], A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        al = cv2.warpAffine(soft, A, (W, H), flags=cv2.INTER_LINEAR)[..., None] * alpha_k
        hd = (cv2.warpAffine(hard, A, (W, H), flags=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        if hd.sum() > 20:
            gain = ring_mean(f, hd, w) / ring_mean(pt, hd, w)       # follow the shot's lighting
            pt = np.clip(pt.astype(np.float32) * np.clip(gain, .85, 1.15), 0, 255)
        o = f.astype(np.float32) * (1 - al) + pt * al
        wr.write(o.astype(np.uint8)); log.append(shapes[i] if alpha_k > .5 else "orig")
    wr.close(); cap.release()
    rep = {"clip": a.clip, "out": a.out, "frames": N, "fps": fps, "audio_offset": a.audio_offset,
           "mouth_roi_in_box": roi, "plates": sorted(k for k in reg if k != "rest"), "map": cmap,
           "track_failures": fails, "low_confidence_frames": sum(1 for v in log if v == "orig"),
           "shapes": "".join({"rest": "-", "orig": "."}.get(s, s) for s in log), "ecc_cc": ccs}
    if a.debug: json.dump(rep, open(a.debug, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("out", "frames", "track_failures", "low_confidence_frames", "plates")}))
    if fails > N * .1: print(f"warning: tracking failed on {fails}/{N} frames; mouth may drift. Use a tighter --box or another --frame", file=sys.stderr)

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
sp = ap.add_subparsers(dest="cmd", required=True)
c = sp.add_parser("crop"); c.add_argument("--clip", required=True); c.add_argument("--frame", type=int, default=0)
c.add_argument("--box", required=True); c.add_argument("--out", required=True); c.add_argument("--size", type=int, default=1024)
r = sp.add_parser("render")
r.add_argument("--clip", required=True); r.add_argument("--frame", type=int, default=0); r.add_argument("--box", required=True)
r.add_argument("--plates", required=True); r.add_argument("--cues", help="Rhubarb JSON (mouthCues)")
r.add_argument("--audio-offset", type=float, default=0.0, help="seconds into the shot where the voice WAV starts")
r.add_argument("--frames", type=int, help="output length (default: clip length)")
r.add_argument("--map", help="JSON overriding the Rhubarb->plate map, e.g. {\"B\":\"E\"}")
r.add_argument("--lead", type=int, default=1, help="show each mouth this many frames before its sound (default 1)")
r.add_argument("--min-hold", type=int, default=2, help="shortest mouth in frames (2 = animating on twos)")
r.add_argument("--min-cc", type=float, default=.70, help="ECC correlation below which the overlay fades out")
r.add_argument("--full-cc", type=float, default=.82, help="ECC correlation for a full-strength overlay")
r.add_argument("--crf", type=int, default=14); r.add_argument("--out", required=True); r.add_argument("--debug")
a = ap.parse_args()
cmd_crop(a) if a.cmd == "crop" else cmd_render(a)
