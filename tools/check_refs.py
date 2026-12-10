#!/usr/bin/env python3
"""Check the reference images a shotlist points at before any clip is generated (cheap, no model).

  check_refs.py --shotlist shotlist.json --out work/check_refs [--set pal_review=0.5]

Per character: the sheet and the cut-out exist and load; the cut-out has a real alpha channel (some transparent and
some opaque pixels, not a white box); no light halo on the alpha edge (> 25% of the edge ring near-white = review);
the cut-out's colours match the sheet's (Bhattacharyya distance of HSV histograms of opaque cut-out pixels vs the
sheet's non-background pixels: >= 0.5 review, >= 0.7 fail - usually the wrong file or an off-model crop).
Per setting: the sheet exists and loads; with "first_frame": true (the sheet is used as the clip's first frame) its
aspect must be within 3% of the shotlist "size" (else review: the model will crop or pad it). Shots: every character / setting a shot names is defined.
Writes <out>.json (+ .md): {overall, items: [{ref, check, severity, reason, value}]}. Exit 0 pass, 2 review, 1 fail.
"""
import argparse, json, os, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import shotlist as SL

T = {"pal_review": 0.5, "pal_fail": 0.7, "halo_review": 0.25, "aspect_tol": 0.03}

def hist(bgr, mask):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], mask, [18, 4, 4], [0, 180, 0, 256, 0, 256]); return cv2.normalize(h, h).flatten()

def bg_mask(bgr):
    """Non-background pixels of a sheet: far (> 40) from the median border colour."""
    b = np.concatenate([bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]]).astype(np.float32); med = np.median(b, 0)
    return ((np.abs(bgr.astype(np.float32) - med).max(2) > 40).astype(np.uint8) * 255)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shotlist", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="override a threshold, e.g. --set pal_review=0.55")
    a = ap.parse_args()
    for kv in a.set: k, v = kv.split("="); T[k] = float(v)
    d = SL.load(a.shotlist); items = []
    def add(ref, check, sev, reason, value=None): items.append({"ref": ref, "check": check, "severity": sev, "reason": reason, "value": value})
    for cid, c in (d.get("characters") or {}).items():
        sheet = cut = None
        if c.get("sheet"):
            p = SL.rp(d, c["sheet"]); sheet = cv2.imread(p, cv2.IMREAD_COLOR) if os.path.isfile(p) else None
            if sheet is None: add(cid, "sheet", "fail", f"sheet {c['sheet']} missing or unreadable")
        if c.get("cutout"):
            p = SL.rp(d, c["cutout"]); cut = cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.isfile(p) else None
            if cut is None: add(cid, "cutout", "fail", f"cut-out {c['cutout']} missing or unreadable")
            elif cut.ndim < 3 or cut.shape[2] != 4: add(cid, "alpha", "fail", f"cut-out {c['cutout']} has no alpha channel"); cut = None
            else:
                al = cut[:, :, 3]; op = float((al > 128).mean()); tr = float((al < 16).mean())
                if op < 0.02 or tr < 0.02: add(cid, "alpha", "fail", f"alpha is not a cut-out ({op:.0%} opaque, {tr:.0%} transparent)", op)
                else:
                    m = (al > 128).astype(np.uint8); ring = (al > 16).astype(np.uint8) * (1 - cv2.erode(m, np.ones((5, 5), np.uint8)))   # visible edge only
                    rg = cut[:, :, :3][ring > 0]; light = float((rg.min(1) > 225).mean()) if len(rg) else 0.0
                    if light > T["halo_review"]: add(cid, "halo", "review", f"{light:.0%} of the alpha edge is near-white (halo from the old background)", round(light, 3))
        if sheet is not None and cut is not None and cut.ndim == 3 and cut.shape[2] == 4:
            dist = float(cv2.compareHist(hist(cut[:, :, :3], (cut[:, :, 3] > 128).astype(np.uint8) * 255), hist(sheet, bg_mask(sheet)), cv2.HISTCMP_BHATTACHARYYA))
            sev = "fail" if dist >= T["pal_fail"] else "review" if dist >= T["pal_review"] else None
            if sev: add(cid, "palette", sev, f"cut-out colours differ from the sheet (distance {dist:.2f}): wrong file or off-model crop?", round(dist, 3))
            else: add(cid, "palette", "pass", f"cut-out matches the sheet (distance {dist:.2f})", round(dist, 3))
    W, H = (d.get("size") or [1280, 720])
    for sid, s in (d.get("settings") or {}).items():
        if not s.get("sheet"): continue
        p = SL.rp(d, s["sheet"]); im = cv2.imread(p) if os.path.isfile(p) else None
        if im is None: add(sid, "sheet", "fail", f"setting sheet {s['sheet']} missing or unreadable"); continue
        r = (im.shape[1] / im.shape[0]) / (W / H)
        if s.get("first_frame") and abs(r - 1) > T["aspect_tol"]: add(sid, "aspect", "review", f"aspect {im.shape[1]}x{im.shape[0]} is {abs(r - 1):.0%} off the {W}x{H} frame", round(r, 3))
    for s in d.get("shots", []):
        for c in s.get("characters", []):
            if c not in (d.get("characters") or {}): add(s["id"], "undefined", "fail", f"shot names character {c!r} that is not defined")
        if s.get("setting") and s["setting"] not in (d.get("settings") or {}): add(s["id"], "undefined", "fail", f"shot names setting {s['setting']!r} that is not defined")
    sev = [i["severity"] for i in items]; overall = "fail" if "fail" in sev else "review" if "review" in sev else "pass"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"overall": overall, "thresholds": T, "items": items}, open(a.out + ".json", "w"), indent=1)
    open(a.out + ".md", "w").write(f"# check_refs: {overall.upper()}\n\n| ref | check | severity | reason |\n|---|---|---|---|\n"
                                   + "".join(f"| {i['ref']} | {i['check']} | {i['severity']} | {i['reason']} |\n" for i in items))
    for i in items:
        if i["severity"] != "pass": print(f"{i['severity'].upper():6} {i['ref']}: {i['reason']}")
    print(f"CHECK_REFS {overall.upper()} -> {a.out}.json"); sys.exit({"pass": 0, "review": 2, "fail": 1}[overall])

if __name__ == "__main__": main()
