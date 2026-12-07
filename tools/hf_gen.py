#!/usr/bin/env python3
"""Generate a HyperFrames index.html from a frame-based JSON edit description.

Why a generator: the edit is planned in integer frames; HyperFrames wants seconds. This
script applies the rounding rule that made a 14-cut test build frame-exact:
  * every data-start / data-duration = floor(frame/fps, 6 decimals)   (never land after the frame instant)
  * every data-media-start = in/fps + 0.0001 s                         (nudge past the source frame boundary)
Plain round() put 5 of 14 cuts one source frame early with a duplicated frame.
A clip is visible over [start, start+duration); a fade that must be complete on the last
frame N-1 has to finish at (N-1)/fps (the script does this for "fade_out_frames").

Config (see examples/hf_edit.json):
{ "fps":24, "width":1280, "height":720, "total":120, "gsap":"assets/gsap.min.js",
  "audio": {"src":"assets/song.wav", "in":0},            # in = song in-point in frames
  "videos": [{"start":0,"frames":60,"src":"assets/a.mp4","in":0}],
  "images": [{"start":60,"frames":12,"src":"assets/freeze.png"}],   # freeze frames = stills extracted with ffmpeg
  "flashes": [{"start":60,"frames":2,"color":"#fff"}],
  "texts": [{"id":"title","start":0,"frames":120,"html":"<h1>..</h1>","var":"title"}],  # var binds data-var-text
  "variables": [{"id":"title","type":"string","default":"Black Friday"}],
  "anim": [{"sel":"#title h1","from":{"opacity":0,"y":20},"to":{"opacity":1,"y":0,"ease":"power3.out"},"at":0,"frames":12}],
  "css": "...", "fade_out_frames": 12 }
Example: hf_gen.py edit.json -o index.html   (then: hyperframes check --json . ; hyperframes render . -o renders/cut.mp4)
"""
import argparse, json, math
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("config"); ap.add_argument("-o", "--out", default="index.html")
a = ap.parse_args(); C = json.load(open(a.config)); F = C.get("fps", 24); W, H = C.get("width", 1280), C.get("height", 720); N = C["total"]
t = lambda f: f"{math.floor(f / F * 1e6) / 1e6:.6f}"
tm = lambda f: f"{f / F + 1e-4:.6f}"
els, js, z = [], [], 1
for i, v in enumerate(C.get("videos", [])):
    els.append(f'<video id="v{i}" class="clip media" data-start="{t(v["start"])}" data-duration="{t(v["frames"])}" data-media-start="{tm(v.get("in", 0))}" data-track-index="0" src="{v["src"]}" muted playsinline style="z-index:{z + i}"></video>')
for i, m in enumerate(C.get("images", [])):
    els.append(f'<img id="img{i}" class="clip media" data-start="{t(m["start"])}" data-duration="{t(m["frames"])}" data-track-index="1" src="{m["src"]}" style="z-index:30">')
for i, fl in enumerate(C.get("flashes", [])):
    els.append(f'<div id="flash{i}" class="clip" data-start="{t(fl["start"])}" data-duration="{t(fl["frames"])}" data-track-index="2" style="position:absolute;inset:0;background:{fl.get("color", "#fff")};z-index:40"></div>')
for x in C.get("texts", []):
    inner = x["html"]
    if x.get("var"): inner = inner.replace("<span", f'<span data-var-text="{x["var"]}"', 1) if "<span" in inner else f'<span data-var-text="{x["var"]}">{inner}</span>'
    els.append(f'<div id="{x["id"]}" class="clip txt" data-start="{t(x["start"])}" data-duration="{t(x["frames"])}" data-track-index="{x.get("track", 3)}" style="z-index:50">{inner}</div>')
for an in C.get("anim", []):
    to = dict(an["to"]); to["duration"] = float(t(an["frames"]))
    js.append(f'tl.fromTo({json.dumps(an["sel"])},{json.dumps(an["from"])},{json.dumps(to)},{t(an["at"])});')
if C.get("fade_out_frames"):
    n = C["fade_out_frames"]
    els.append(f'<div id="fadeout" class="clip" data-start="{t(N - n)}" data-duration="{t(n)}" data-track-index="9" style="position:absolute;inset:0;background:#000;opacity:0;z-index:99"></div>')
    js.append(f'tl.fromTo("#fadeout",{{opacity:0}},{{opacity:1,duration:{float(t(n - 1))},ease:"none"}},{t(N - n)});')
au = C.get("audio")
aud = f'<audio id="music" class="clip" data-start="0" data-duration="{t(N)}" data-media-start="{(au.get("in", 0) / F):.6f}" data-track-index="8" src="{au["src"]}"></audio>' if au else ""
vars_ = json.dumps(C.get("variables", []), ensure_ascii=False).replace("'", "&#39;")
html = f"""<!doctype html>
<html lang="en" data-composition-variables='{vars_}'>
<head><meta charset="utf-8"><meta name="viewport" content="width={W}, height={H}"><script src="{C.get('gsap', 'assets/gsap.min.js')}"></script>
<style>
html,body{{margin:0;width:{W}px;height:{H}px;overflow:hidden;background:#000}}
#root{{position:relative;width:{W}px;height:{H}px;overflow:hidden;background:#000}}
.media{{position:absolute;left:0;top:0;width:{W}px;height:{H}px;object-fit:cover}}
.txt{{position:absolute;inset:0}}
{C.get('css', '')}
</style></head>
<body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{t(N)}" data-width="{W}" data-height="{H}" data-fps="{F}">
{chr(10).join(els)}
{aud}
</div>
<script>
window.__timelines=window.__timelines||{{}};
const tl=gsap.timeline({{paused:true}});
{chr(10).join(js)}
window.__timelines["main"]=tl;
tl.seek(0);
</script>
</body></html>
"""
open(a.out, "w").write(html); print(f"wrote {a.out}: {len(els)} elements, {N} frames = {N / F:.6f} s")
