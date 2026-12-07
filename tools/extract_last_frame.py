#!/usr/bin/env python3
"""Extract the last (or Nth-from-last) frame of a video as PNG, for image-to-video chaining.

Example: extract_last_frame.py piece1.mp4 piece1_last.png
"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import read_frames
import cv2
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("out_png")
ap.add_argument("--from-end", type=int, default=1, help="1 = very last frame (default)")
a = ap.parse_args()
fr = read_frames(a.video)
if not fr: sys.exit("no frames decoded")
cv2.imwrite(a.out_png, fr[-a.from_end]); print(f"{a.out_png}: frame {len(fr)-a.from_end} of {len(fr)}, {fr[-1].shape[1]}x{fr[-1].shape[0]}")
