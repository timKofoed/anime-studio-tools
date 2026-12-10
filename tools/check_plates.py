#!/usr/bin/env python3
"""Check viseme mouth plates before rendering and list the ones to regenerate (no need to look at all seven).

    check_plates.py --plates plates/S02 [--ref plates/S02/ref_face.png] --out plates/S02/plates_check.json

Each plate (M N A I U E O, any of .png/.jpg/.webp) is compared with the reference face crop it was edited from:
  missing      the plate file is not there                                                     -> regenerate
  pose         after registering the plate on the face around the mouth (ECC affine), the head moved more than
               4% of the crop or was scaled/rotated more than 4% (the plate no longer fits the clip's face)
  jaw          more than 2.5% of the pixels of the lower face AROUND the mouth (cheeks, jaw line, chin, nose tip)
               changed by > 40 levels after registration: the edit redrew the jaw or chin
  no_change    an open plate (A I U E O) differs from the reference by < 4 levels in the mouth zone: the edit did
               nothing (M and N may stay close to the reference)
  same_as      two open plates are nearly identical in the mouth zone (mean difference < 3 levels): one shape is missing
Changes in the upper face (eyes, brows, hair) are measured and reported but never fail: only the mouth is pasted.
Writes the JSON report (per plate: ok, reasons, metrics; "regenerate": [names]); last line PLATES OK|REGENERATE: names.
Exit 0 all good, 1 some plate must be regenerated (or the reference is missing). Deterministic.
Regenerate with the same GenerateImage prompt (docs/recipes/lipsync-visemes.md, step 2) and run this again.
"""
import argparse, glob, json, os, sys
import numpy as np
import cv2

PLATES = ["M", "N", "A", "I", "U", "E", "O"]; OPEN = {"A", "I", "U", "E", "O"}
TH = {"pose_shift": 0.04, "pose_scale": 0.04, "jaw_frac": 0.025, "jaw_level": 40, "min_mouth_change": 4.0, "same_as": 3.0}

def find(d, name):
    hits = [p for p in sorted(glob.glob(os.path.join(d, name + ".*"))) if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    return hits[0] if hits else None

def zones(w):
    mouth = np.zeros((w, w), np.uint8); mouth[int(.55 * w):int(.86 * w), int(.30 * w):int(.70 * w)] = 1
    lower = np.zeros((w, w), np.uint8); lower[int(.42 * w):int(.97 * w), int(.12 * w):int(.88 * w)] = 1
    ring = lower * (1 - cv2.dilate(mouth, np.ones((max(3, w // 40),) * 2, np.uint8)))
    upper = np.zeros((w, w), np.uint8); upper[int(.05 * w):int(.42 * w), int(.1 * w):int(.9 * w)] = 1
    return mouth, ring, upper

def check(ref, img, w):
    g0 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32); g1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mouth, ring, upper = zones(w); track = (1 - mouth).astype(np.uint8)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5); warp = np.eye(2, 3, dtype=np.float32); ok = True
    try:
        _, warp = cv2.findTransformECC(cv2.GaussianBlur(g0, (0, 0), 2), cv2.GaussianBlur(g1, (0, 0), 2), warp, cv2.MOTION_AFFINE, crit, track, 5)
    except cv2.error:
        ok = False
    reg = cv2.warpAffine(img, warp, (w, w), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    d = np.abs(reg.astype(np.int16) - ref.astype(np.int16)).max(2).astype(np.float32); d = cv2.GaussianBlur(d, (0, 0), 1.0)
    A = warp[:, :2]; sc = float(np.sqrt(abs(np.linalg.det(A)))); rot = float(abs(A[0, 1] - A[1, 0]) / 2)
    shift = float(np.hypot(warp[0, 2] + (A[0, 0] - 1) * w / 2 + A[0, 1] * w / 2, warp[1, 2] + A[1, 0] * w / 2 + (A[1, 1] - 1) * w / 2)) / w
    m = {"ecc_ok": ok, "shift_frac": round(shift, 4), "scale": round(sc, 4), "rotation": round(rot, 4),
         "jaw_changed_frac": round(float((d[ring > 0] > TH["jaw_level"]).mean()), 4), "mouth_change": round(float(d[mouth > 0].mean()), 2),
         "upper_changed_frac": round(float((d[upper > 0] > TH["jaw_level"]).mean()), 4)}
    return m, reg

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--plates", required=True); ap.add_argument("--ref"); ap.add_argument("--out")
    ap.add_argument("--set", action="append", default=[], help="threshold override, e.g. --set jaw_frac=0.08")
    a = ap.parse_args()
    for kv in a.set: k, v = kv.split("=", 1); TH[k] = float(v)
    refp = a.ref or find(a.plates, "ref_face")
    if not refp or not os.path.isfile(refp): print("PLATES REGENERATE: reference face crop missing (viseme_lipsync.py crop)"); return 1
    ref = cv2.imread(refp); w = min(ref.shape[:2]); ref = cv2.resize(ref, (w, w), interpolation=cv2.INTER_AREA)
    rows, regs = {}, {}
    for k in PLATES:
        p = find(a.plates, k)
        if not p: rows[k] = {"ok": False, "reasons": ["missing"], "file": None}; continue
        img = cv2.resize(cv2.imread(p), (w, w), interpolation=cv2.INTER_AREA); m, reg = check(ref, img, w); regs[k] = reg; why = []
        if not m["ecc_ok"]: why.append("pose: could not register the plate on the reference face")
        if m["shift_frac"] > TH["pose_shift"] or abs(m["scale"] - 1) > TH["pose_scale"] or m["rotation"] > TH["pose_scale"]:
            why.append(f"pose: head moved {m['shift_frac']:.1%} of the crop, scale {m['scale']:.3f}, rotation {m['rotation']:.3f}")
        if m["jaw_changed_frac"] > TH["jaw_frac"]: why.append(f"jaw: {m['jaw_changed_frac']:.0%} of the lower face around the mouth changed")
        if k in OPEN and m["mouth_change"] < TH["min_mouth_change"]: why.append(f"no_change: mouth zone differs by only {m['mouth_change']:.1f} levels")
        rows[k] = {"ok": not why, "reasons": why, "file": p, "metrics": m}
    mouth, _, _ = zones(w); opened = [k for k in PLATES if k in OPEN and k in regs]
    for i, x in enumerate(opened):
        for y in opened[i + 1:]:
            dd = float(np.abs(regs[x].astype(np.int16) - regs[y].astype(np.int16)).max(2)[mouth > 0].mean())
            if dd < TH["same_as"]:
                rows[y]["ok"] = False; rows[y]["reasons"].append(f"same_as: mouth nearly identical to {x} ({dd:.1f} levels)")
    regen = [k for k in PLATES if not rows[k]["ok"]]
    rep = {"plates": a.plates, "ref": refp, "size": w, "thresholds": TH, "regenerate": regen, "results": rows}
    out = a.out or os.path.join(a.plates, "plates_check.json"); json.dump(rep, open(out, "w"), indent=1)
    for k in regen: print(f"{k}: " + "; ".join(rows[k]["reasons"]))
    print(f"PLATES {'OK' if not regen else 'REGENERATE: ' + ' '.join(regen)} -> {out}")
    return 1 if regen else 0

if __name__ == "__main__":
    sys.exit(main())
