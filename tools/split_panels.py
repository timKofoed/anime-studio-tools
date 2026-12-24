#!/usr/bin/env python3
"""Split a comic page into panels along white (or black) gutters and write one PNG per panel.

    split_panels.py page.png --outdir work/panels [--min-gap 6] [--min-panel 80] [--dark]
Rows/columns count as gutter when nearly uniform and bright (or dark with --dark). Prints each panel's box
(x0,y0,x1,y1 in page pixels). Splits horizontal strips first, then each strip vertically. Check the output by eye.
"""
import argparse, json, os, sys
import numpy as np, cv2

def runs(mask, min_gap):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None: s = i
        if not v and s is not None:
            if i - s >= min_gap: out.append((s, i))
            s = None
    if s is not None and len(mask) - s >= min_gap: out.append((s, len(mask)))
    return out

def cuts(gray, axis, a):
    prof_mean = gray.mean(axis=axis); prof_std = gray.std(axis=axis)
    gut = ((prof_mean < 25) if a.dark else (prof_mean > 235)) & (prof_std < 12)
    g = runs(gut, a.min_gap); n = len(gut); edges = [0]
    for s, e in g: edges += [s, e]
    edges.append(n); spans = []
    for i in range(0, len(edges), 2):
        s, e = edges[i], edges[i + 1]
        if e - s >= a.min_panel: spans.append((s, e))
    return spans

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("page"); ap.add_argument("--outdir", required=True)
ap.add_argument("--min-gap", type=int, default=6); ap.add_argument("--min-panel", type=int, default=80)
ap.add_argument("--dark", action="store_true")
a = ap.parse_args()
img = cv2.imread(a.page)
if img is None:
    sys.exit(f"could not read image: {a.page}")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
os.makedirs(a.outdir, exist_ok=True); boxes = []
for y0, y1 in cuts(gray, 1, a):
    for x0, x1 in cuts(gray[y0:y1], 0, a):
        # trim the thin panel border lines
        boxes.append([int(x0), int(y0), int(x1), int(y1)])
for i, (x0, y0, x1, y1) in enumerate(boxes, 1):
    p = os.path.join(a.outdir, f"panel{i}.png"); cv2.imwrite(p, img[y0:y1, x0:x1])
    print(f"panel{i}: {x0},{y0},{x1},{y1}  ({x1 - x0}x{y1 - y0})  -> {p}")
json.dump({"page": a.page, "panels": boxes}, open(os.path.join(a.outdir, "panels.json"), "w"), indent=1)
