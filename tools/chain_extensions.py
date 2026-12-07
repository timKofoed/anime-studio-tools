#!/usr/bin/env python3
"""Join chained GenerateVideo pieces into one clip.

Pieces must be given in order; piece 2..N are image-to-video continuations whose first
frame duplicates the previous piece's last frame, so it is dropped (--drop-first 1).
Every piece is scaled to the target size (extensions often come back 736x416 while the
first text-to-video piece is 848x480) and resampled to the target fps. Optionally trims
to an exact frame count.

Example: chain_extensions.py a.mp4 b.mp4 c.mp4 -o chained.mp4 --frames 336
"""
import argparse, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import probe
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("pieces", nargs="+"); ap.add_argument("-o", "--out", required=True)
ap.add_argument("--size", default="848x480"); ap.add_argument("--fps", type=float, default=24)
ap.add_argument("--drop-first", type=int, default=1, help="frames dropped from each continuation")
ap.add_argument("--frames", type=int, help="trim result to exactly this many frames")
ap.add_argument("--crf", type=int, default=16)
a = ap.parse_args()
w, h = a.size.split("x"); fc = []; ins = []
for i, p in enumerate(a.pieces):
    ins += ["-i", p]
    drop = f",trim=start_frame={a.drop_first},setpts=PTS-STARTPTS" if i and a.drop_first else ""
    fc.append(f"[{i}:v]scale={w}:{h}:flags=lanczos,fps={a.fps},setsar=1{drop}[v{i}]")
cat = "".join(f"[v{i}]" for i in range(len(a.pieces))) + f"concat=n={len(a.pieces)}:v=1:a=0"
if a.frames: cat += f",trim=end_frame={a.frames},setpts=PTS-STARTPTS"
subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", ";".join(fc) + ";" + cat + "[v]",
                "-map", "[v]", "-r", str(a.fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf), a.out], check=True)
joins = []; acc = 0
for i, p in enumerate(a.pieces[:-1]):
    acc += probe(p)["frames"] - (a.drop_first if i else 0); joins.append(acc)
info = probe(a.out); print(f"join frame indices (first frame of each continuation, use for --joins): {','.join(map(str, joins))}"); print(f"{a.out}: {info['frames']} frames, {info['frames']/a.fps:.3f}s, {info['width']}x{info['height']}")
if a.frames and info["frames"] != a.frames: sys.exit(f"WARNING: only {info['frames']} frames available (< {a.frames})")
