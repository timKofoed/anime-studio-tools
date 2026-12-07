#!/usr/bin/env python3
"""Labelled frame sheet at true brightness: 6 frames per row, one row per clip, each tile labelled clip@frame.

    sheet_frames.py out.png shots/s1.mp4:0,24,48,72,96,120 final/scene.mp4:0,72,175,262
Labels are drawn with OpenCV, so this works even when ffmpeg has no drawtext filter.
"""
import argparse, numpy as np, cv2
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out"); ap.add_argument("clips", nargs="+", metavar="clip.mp4:f1,f2,...")
a = ap.parse_args(); rows = []; blank = np.zeros((180, 320, 3), np.uint8)
for arg in a.clips:
    p, fs = arg.rsplit(":", 1); fs = [int(x) for x in fs.split(",")][:6]; cap = cv2.VideoCapture(p); fr = []
    for f in fs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, im = cap.read()
        im = cv2.resize(im, (320, 180)) if ok else blank.copy()
        cv2.putText(im, f"{p.split('/')[-1]}@{f}", (4, 14), 0, 0.4, (0, 255, 255), 1); fr.append(im)
    rows.append(np.hstack(fr + [blank] * (6 - len(fr))))
cv2.imwrite(a.out, np.vstack(rows)); print("wrote", a.out)
