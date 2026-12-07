#!/usr/bin/env python3
"""Remove a light event (e.g. a phone glow) from a clip to get a dark base plate, and
build a multiplicative light ratio map for add_flashes.py.

Method: brightness (mean luma) per frame; baseline = median luma in --dark-window;
glow plate = peak frame - dark reference frame; for frames inside --event-window
subtract glow * (luma - baseline)/(peak - baseline). The ratio map is
blur(peak)/blur(dark), clipped to [1, --max-ratio], blurred to tolerate small drift.

Example: remove_glow.py window.mp4 -o dark.mp4 --ratio ratio.npy --dark-window 2.5,3.6 --event-window 3.5,7
"""
import argparse, sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import read_frames, Writer
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--ratio", help="save light ratio map (.npy)")
ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--dark-window", required=True, help="start,end seconds of a dark (no light) stretch")
ap.add_argument("--dark-ref", type=float, help="time of the dark reference frame (default: end of dark window - 0.2)")
ap.add_argument("--event-window", required=True, help="start,end seconds that contain the light event")
ap.add_argument("--blur", type=float, default=25); ap.add_argument("--max-ratio", type=float, default=6)
a = ap.parse_args()
fr = [f.astype(np.float32) for f in read_frames(a.video)]
Y = np.array([cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY).mean() for f in fr])
d0, d1 = map(float, a.dark_window.split(",")); e0, e1 = map(float, a.event_window.split(","))
base = np.median(Y[int(d0 * a.fps):int(d1 * a.fps)])
ev = range(int(e0 * a.fps), min(len(fr), int(e1 * a.fps) + 1))
pk = max(ev, key=lambda i: Y[i]); dref = int((a.dark_ref if a.dark_ref is not None else d1 - 0.2) * a.fps)
glow = np.clip(fr[pk] - fr[dref], 0, None); gY = max(Y[pk] - base, 1e-3)
if a.ratio:
    r = (cv2.GaussianBlur(fr[pk], (0, 0), a.blur) + 4) / (cv2.GaussianBlur(fr[dref], (0, 0), a.blur) + 4)
    np.save(a.ratio, np.clip(r, 1, a.max_ratio).astype(np.float32))
h, w = fr[0].shape[:2]; W = Writer(a.out, w, h, a.fps)
for i, f in enumerate(fr):
    t = i / a.fps; k = np.clip((Y[i] - base) / gY, 0, 1) if e0 <= t <= e1 else 0.0
    W.write(np.clip(f - k * glow, 0, 255))
print(f"{a.out}: {W.close()} frames; baseline luma {base:.1f}, peak {Y[pk]:.1f} at {pk/a.fps:.3f}s, dark ref {dref/a.fps:.3f}s"
      + (f"; ratio map -> {a.ratio}" if a.ratio else ""))
