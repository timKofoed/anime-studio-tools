#!/usr/bin/env python3
"""Measure per-frame mean luma (ffmpeg signalstats YAVG) and report flash timing.

Reports, for each detected flash: ramp-on (first frame above base+--on-delta),
full (first frame above base + --full-frac*(max-base)), and off (first frame back below
the on threshold). Times are offset by --offset so you can report absolute timeline times.

Example: measure_brightness.py cut.mp4 --start 48 --end 63
"""
import argparse, subprocess, re, tempfile, os, numpy as np, json
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("video"); ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float)
ap.add_argument("--fps", type=float, default=24); ap.add_argument("--on-delta", type=float, default=1.5)
ap.add_argument("--full-frac", type=float, default=0.8); ap.add_argument("--json", action="store_true")
ap.add_argument("--dump", help="write per-frame YAVG csv")
a = ap.parse_args()
with tempfile.TemporaryDirectory() as tmpdir:
    tmp = os.path.join(tmpdir, "yavg.txt")
    cmd = ["ffmpeg", "-v", "error"]
    cmd += ["-ss", str(a.start)] if a.start else []
    cmd += ["-t", str(a.end - a.start)] if a.end else []
    cmd += ["-i", a.video, "-vf", f"signalstats,metadata=print:key=lavfi.signalstats.YAVG:file={tmp}", "-f", "null", "-"]
    subprocess.run(cmd, check=True)
    with open(tmp) as fh:
        v = np.array([float(x) for x in re.findall(r"YAVG=([\d.]+)", fh.read())])
base, top = float(np.median(v)), float(v.max()); on = v > base + a.on_delta; full = v > base + a.full_frac * (top - base)
T = lambda i: round(a.start + i / a.fps, 3); ev = []; cur = None
for i in range(1, len(v)):
    if on[i] and not on[i - 1]: cur = {"on": T(i)}
    if full[i] and not full[i - 1] and cur is not None and "full" not in cur: cur["full"] = T(i)
    if on[i - 1] and not on[i] and cur is not None: cur["off"] = T(i); ev.append(cur); cur = None
if cur: ev.append(cur)
if a.dump: open(a.dump, "w").write("t,yavg\n" + "\n".join(f"{T(i)},{y:.2f}" for i, y in enumerate(v)))
res = dict(frames=len(v), base=round(base, 2), max=round(top, 2), flashes=ev)
if a.json: print(json.dumps(res, indent=1))
else:
    print(f"{len(v)} frames, base YAVG {base:.1f}, max {top:.1f}")
    for k, e in enumerate(ev, 1): print(f" flash {k}: ramp-on {e.get('on')}  full {e.get('full')}  off {e.get('off')}")
    print(" note: the first ramp frame may sit below the detection threshold, so ramp-on can read ~1 frame late.")
