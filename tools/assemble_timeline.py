#!/usr/bin/env python3
"""Assemble a frame-exact cut from a JSON or YAML timeline, optionally fade to black and
mux audio, then verify every boundary and the total length.

Timeline example (JSON; YAML with the same keys works if PyYAML is installed):
{"fps": 24, "size": [848, 480], "crf": 18, "out": "cut.mp4",
 "segments": [
   {"label": "room",  "src": "room.mp4",  "in": 0,  "frames": 432},
   {"label": "walk",  "src": "walk.mp4",  "in": 0,  "frames": 360},
   {"label": "phone", "src": "phone.mp4", "frames": 360}],
 "fade_out": {"start": 220.0, "dur": 3.0},
 "audio": {"src": "song.m4a", "out": "cut_audio.mp4", "bitrate": "192k", "fade_with_video": true}}
'in' is the in-point in source frames. Segment boundaries are reported in seconds;
fade_out is applied so the LAST frame is fully black. Audio: video stream copied, AAC,
trimmed to the video length; if the song is longer it gets the same fade as the picture,
if shorter it simply ends. The video timing is never changed to fit the song.

Example: assemble_timeline.py timeline.json --report report.json
"""
import argparse, json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvlib import probe
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("timeline"); ap.add_argument("--out", help="override output path")
ap.add_argument("--report", help="write verification report JSON"); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
txt = open(a.timeline).read()
if a.timeline.endswith((".yml", ".yaml")):
    import yaml; T = yaml.safe_load(txt)
else: T = json.loads(txt)
B = os.path.dirname(os.path.abspath(a.timeline)); P = lambda p: p if os.path.isabs(p) else os.path.join(B, p)
fps = T.get("fps", 24); w, h = T.get("size", [848, 480]); out = a.out or P(T["out"]); segs = T["segments"]
total = sum(s["frames"] for s in segs); t = 0; plan = []
for s in segs:
    info = probe(P(s["src"])); avail = info["frames"] - s.get("in", 0)
    if avail < s["frames"]: sys.exit(f"segment {s.get('label')} needs {s['frames']} frames, source has {avail} after in-point")
    plan.append(dict(label=s.get("label", os.path.basename(s["src"])), start=round(t / fps, 3), end=round((t + s["frames"]) / fps, 3), frames=s["frames"])); t += s["frames"]
for p in plan: print(f"{p['start']:8.3f} - {p['end']:8.3f}  {p['frames']:5d}f  {p['label']}")
print(f"total {total} frames = {total / fps:.3f}s")
if a.dry_run: sys.exit(0)
ins, fc = [], []
for i, s in enumerate(segs):
    ins += ["-i", P(s["src"])]
    fc.append(f"[{i}:v]fps={fps},scale={w}:{h}:flags=lanczos,setsar=1,trim=start_frame={s.get('in', 0)}:end_frame={s.get('in', 0) + s['frames']},setpts=PTS-STARTPTS[v{i}]")
chain = "".join(f"[v{i}]" for i in range(len(segs))) + f"concat=n={len(segs)}:v=1:a=0"
fo = T.get("fade_out")
if fo:  # make the last frame fully black: fade ends one frame before the end
    chain += f",fade=t=out:st={fo['start']}:d={fo['dur'] - 1 / fps:.6f}"
subprocess.run(["ffmpeg", "-v", "error", "-y", *ins, "-filter_complex", ";".join(fc) + ";" + chain + "[v]", "-map", "[v]",
                "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(T.get("crf", 18)), out], check=True)
info = probe(out); ok = info["frames"] == total
rep = dict(out=out, frames=info["frames"], duration=info["duration"], expected_frames=total, ok=ok, segments=plan)
print(f"{out}: {info['frames']} frames, {info['duration']:.3f}s  {'OK' if ok else 'MISMATCH'}")
au = T.get("audio")
if au:
    adur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", P(au["src"])], capture_output=True, text=True).stdout)
    vdur = total / fps; af = f"atrim=0:{vdur}"
    if adur > vdur and fo and au.get("fade_with_video", True): af += f",afade=t=out:st={fo['start']}:d={fo['dur']}"
    aout = P(au.get("out", os.path.splitext(out)[0] + "_audio.mp4"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-i", P(au["src"]), "-map", "0:v", "-map", "1:a", "-c:v", "copy",
                    "-af", af, "-c:a", "aac", "-b:a", au.get("bitrate", "192k"), "-t", str(vdur), aout], check=True)
    rep["audio"] = dict(out=aout, song_duration=round(adur, 3), video_duration=vdur, note="song longer: trimmed with fade" if adur > vdur else "song shorter: audio ends early")
    print(f"audio: song {adur:.3f}s vs video {vdur:.3f}s -> {aout} ({rep['audio']['note']})")
if a.report: json.dump(rep, open(a.report, "w"), indent=1)
sys.exit(0 if ok else 1)
