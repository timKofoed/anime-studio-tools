# Code-rendered shots

Render parts of a shot with code instead of a video model: skies, weather, light flashes, particles and magic, parallax layers, slow camera moves, speed lines and panel transitions. Frames are stepped by index, so every frame is exact and repeatable, and timed light lands on the exact frame of a song beat. Two first-class uses:

1. **Layers around generated characters:** a code-rendered background or effect layer, with an existing character clip or cut-out composited in front and relit by the same light cues.
2. **Comic-book / motion-comic mode:** still manhwa or comic panels brought to life with code layers and minimal animation, instead of full animation.

Example: `examples/storm_scene.html` + `examples/storm_cues.json` (a night storm sky with beat-locked lightning, the proof-of-concept shot).

```bash
PY=$ANIME_STUDIO/envs/core/bin/python; T=$ANIME_STUDIO/tools; EX=$ANIME_STUDIO/examples
```

## 1. When to use code vs AI video

| Need | Use | Why |
|---|---|---|
| Sky, clouds, weather (rain, snow, fog, lightning), starfields | **Code** | repeatable, exact timing, cheap to re-render after a tweak |
| Light events on exact frames (lightning on a beat, a lamp, a magic pulse) | **Code**, or `add_flashes.py` on existing footage | frame-exact by construction; verify with `check_code_render.py` |
| Particles, embers, magic trails, speed lines | **Code** | countable, timed, no morphing |
| Very slow camera move on a still | **Code** camera over layers, or `subpixel_pan.py` | no jitter, exact end frame |
| Parallax depth from a panel | **Code** (split the panel into layers) | fixed geometry |
| Character acting, faces, lip sync, body motion | **AI video / i2v**, or drawn animation | code cannot draw convincing acting |
| Complex organic scenes with many interacting objects | **AI video** | faster than building them in code |

Rule of thumb: code for everything that is *timed, repeated or geometric*; generated footage for *performance*. Combine them by compositing.

## 2. Comic-book / motion-comic mode

Still panels plus code layers. Keep the drawing itself; add life around it.

| Layer | How |
|---|---|
| Panel prep | `split_panels.py` for pages; `cutout.py` (BiRefNet) for characters/foreground; `clean_plate.py` (LaMa) to fill behind a cut-out so the layer can move (see animate-still-parts) |
| Parallax depth | background plate, mid layer, character cut-out, foreground layer; move each at a different rate under one camera (far 0.2x, mid 0.5x, character 1x, foreground 1.3x) |
| Slow camera | push-in, pull-out, pan or tilt over the layered panel; keep it slow (a few percent of zoom over several seconds) and ease in/out |
| Weather | rain, snow, fog or dust as a code layer in front of and behind the character (the storm example has background rain; `cue_relight_composite.py --fg-rain` adds foreground rain) |
| Light flashes | lightning, magic, muzzle flash from `cues.json`; relight the character with the same cues |
| Particles / magic | additive particles (embers, sparks, motes) drawn in the page or composited from `--fg-frames` |
| Speed lines / impact frames | radial or parallel lines drawn for a few frames on the impact beat; a 1–2 frame inverted or flat-colour flash |
| Panel transitions | slide, wipe, iris, panel-to-panel push, or a flash on a beat; time them from `cues.json` |
| Minimal character motion | breathing, hair/cloth sway (animate-still-parts warps), eye blink from a second drawing, or a short keyed i2v clip |

Speech bubbles and lettering stay on top and unchanged (protect boxes, as in animate-still-parts). Work at the delivery frame rate (24 or 30 fps) and keep every layer on the same frame grid.

A page for this mode is an HTML file that draws the layers on a canvas (2D or WebGL) inside `window.renderFrame(frame)`. Load panel images with `<img>` from the same folder (the renderer allows local file access) and wait for them before drawing, e.g. `await img.decode()`.

## 3. Deterministic runner

`render_code_frames.mjs` drives headless Chrome over the DevTools protocol using only Node's built-in WebSocket (Node 22+). It calls `window.renderFrame(f)` for each frame index and saves a PNG screenshot. Nothing is captured in real time.

Page contract:
- define `window.renderFrame(frame)`; time is `frame / fps`, never `performance.now()` or `requestAnimationFrame`
- read `window.CUES` (the cues JSON) and `window.RENDER` = `{width, height, fps, frames}`, both set by the renderer before the first frame
- size the canvas from `window.RENDER` so test renders at low resolution work
- use seeded pseudo-random numbers only (e.g. mulberry32), so every run is identical
- no network resources; keep everything in the page or next to it

```bash
# test stills
node $T/render_code_frames.mjs --page $EX/storm_scene.html --cues $EX/storm_cues.json --out test --frames 0,46,240
# full shot, 4 parallel Chrome instances
node $T/render_code_frames.mjs --page $EX/storm_scene.html --cues $EX/storm_cues.json --out frames_bg --workers 4
# a slice, or low resolution for a quick look
node $T/render_code_frames.mjs --page scene.html --cues cues.json --out part --range 0:89
node $T/render_code_frames.mjs --page scene.html --cues cues.json --out small --width 640 --height 360
```

Output: `<out>/f%04d.png` (lossless) and `render_stats.json` with wall time and ms per frame. Options: `--frames`, `--range A:B`, `--workers N`, `--width/--height`, `--chrome PATH` (or `CHROME_BIN`), `--gpu`, `--timeout MS`. The renderer fails if the page throws, if `renderFrame` is missing, or if a frame has the wrong size.

**GPU-less Linux (the render box):** default flags use software rendering (`--enable-unsafe-swiftshader --use-gl=angle --use-angle=swiftshader`). It is slower than a GPU but deterministic and needs no display.

**Tim's Mac (Apple GPU):** add `--gpu` to use Chrome's Metal backend, which is much faster for heavy shaders. GPU output can differ slightly from SwiftShader (rounding, anti-aliasing), so render a whole shot on one backend and compare a few frames before switching. Not yet measured on the Mac.

Encode only at the end, from PNG frames:
```bash
ffmpeg -framerate 30 -i frames_final/f%04d.png -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -movflags +faststart shot.mp4
ffmpeg -framerate 30 -i frames_final/f%04d.png -i song_clip.wav -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest shot_song.mp4
```
Never use intermediate JPG frames.

## 4. Beats to cues to shader uniforms and character relight (single source of truth)

`cues.json` holds every timed event. The page, the character relight and the checker all read it, so they cannot drift apart.

```json
{
  "fps": 30, "num_frames": 270, "duration_s": 9.0, "width": 1920, "height": 1080,
  "envelope": {"pre_level": 0.22, "hold_level": 0.86, "decay": 0.32,
               "restrike_level": 0.82, "restrike_decay": 0.36, "restrike_frames": 10},
  "events": [
    {"name": "lightning_1", "peak_frame": 46, "intensity": 0.85, "x": 0.24, "y": 0.74,
     "seed": 101, "duration_frames": 14},
    {"name": "lightning_3", "peak_frame": 156, "intensity": 0.92, "x": 0.3, "y": 0.74,
     "seed": 313, "duration_frames": 18, "restrike_offset_frames": 4}
  ]
}
```

- `peak_frame`: the frame where the event is at full strength. One frame before is a faint leader (`pre_level`), then it decays.
- `restrike_offset_frames`: optional second peak (double lightning).
- `x`, `y`: event origin (0..1), used for the flash centre and the direction of the character's rim light.
- `seed`: shape seed (e.g. the bolt shape), so the same event always looks the same.

Build it from song analysis:
```bash
$PY $T/analyze_song.py song.wav --out ana/            # song venv; writes analysis.json with beats and bars
$PY $T/beats_to_cues.py ana/analysis.json -o cues.json --start 70 --duration 9 --fps 30 --every 2
$PY $T/beats_to_cues.py ana/analysis.json -o cues.json --start 70 --duration 9 --source bars
$PY $T/beats_to_cues.py ana/analysis.json -o cues.json --start 70 --duration 9 \
    --at 71.517,73.352,75.209,77.996 --set 2:x=0.3,double=1 --set 3:x=0.72,double=1,intensity=1
```
`--start` is the song time that becomes frame 0 of the clip. Each event is snapped to the nearest frame; the printout shows the snap error in ms (keep it under half a frame, 17 ms at 30 fps). `--set IDX:KEY=VAL` overrides one event (`double=1` adds a restrike 4 frames later).

In the page, compute the event level for the current frame from `window.CUES` with the same envelope and pass it to the shader as uniforms (see `getStrikeState` in the storm example).

### Character in front, relit by the same cues

```bash
# still cut-out (cutout.py) with a slow push-in, drift and breathing
$PY $T/cue_relight_composite.py --bg frames_bg --cues cues.json --cutout char.png --out frames_comp \
    --final-dir frames_final --fg-rain --height 940 --push 0.05 --drift 10 --breath 3.5 \
    --grade 0.56,0.64,0.84 --grade-gamma 1.12,1.10,1.04 --workers 4

# keyed clip: RGBA PNG frames (e.g. an i2v clip on green, keyed to alpha)
$PY $T/cue_relight_composite.py --bg frames_bg --cues cues.json --char-frames char_rgba/ --out frames_comp --height 940
```

Per frame the tool reads the cue level and origin and applies:
- an ambient `--grade` so the character sits in the scene's light, plus a passive rim from `--rim-dir`
- during an event: a multiplicative lift (stronger on bright armour) and a directional rim on the silhouette edges facing the event
- self-lit areas (saturated red glow by default, or `--emissive-mask`) keep their own light

Pixels with alpha 0 are copied unchanged from the background. `--out` holds the composite with the character only; `--final-dir` adds foreground layers (`--fg-rain`, or `--fg-frames` with an RGBA sequence of particles or magic, `--fg-mode add|over`). Other options: `--char-x`, `--anchor bottom|top`, `--scale`, `--keep-largest`, `--decontaminate GREY` (remove a light sheet background from edge pixels), `--fade-edge right:4` (soften a straight crop edge), `--char-offset`.

For a green-screen character clip, key it to RGBA PNG frames first (`cutout.py` works per frame for stills; for clips, key with the same green-minus-red/blue threshold, despill and choke as `key_composite.py`). `key_composite.py` itself writes a finished composite, not an alpha clip.

## 5. Anime / manhwa look tips

- Keep the calm base dark. Flashes need headroom; a bright base turns milky when lit.
- Painterly or cel look: soft stepped shading (mix a quantized value with the smooth one) instead of hard posterize bands.
- Give depth with layers moving at different speeds: high clouds, low fast scud in front of the bolts, distant ridges, fog banks, near silhouettes.
- Ridged noise makes craggy peaks; plain noise makes smooth hills.
- Lightning: midpoint-displaced polyline with branches, a thin white core, a coloured inner glow and a wide soft halo; light the clouds around it (subsurface scatter) and rim the ridges facing it.
- Rain: thin slanted streaks in two or three layers with different speeds; brighten them during flashes.
- Tone-map highlights (e.g. an ACES-style curve) and add a soft vignette.
- Character: grade it into the scene, keep its own glows, and light the rim on the side facing the flash. Close small holes in the alpha before computing silhouette normals, otherwise interior holes get rim light.
- Judge stills at full resolution on calm and peak frames, and watch the clip at normal speed for motion feel.

## 6. QA gate

```bash
$PY $T/check_code_render.py --frames frames_comp --cues cues.json --background frames_bg --json qa_comp.json
$PY $T/check_code_render.py --frames frames_final --cues cues.json --video shot.mp4 --json qa_final.json
$PY $T/check_matte_leak.py --comp frames_comp/ --plate frames_bg/ --sample 8
$PY $T/measure_brightness.py shot.mp4 --fps 30     # independent flash timing readout
```

`check_code_render.py` checks and prints the exact failing frames:
- **frames:** all frames `0..num_frames-1` present, correct size; `--video` frame count, fps, size and duration
- **timing:** each event (and restrike) is brightest on its `peak_frame`, and rises at least `--min-flash-delta` above the calm level
- **relight:** with `--background` (the frames before the character), the character area brightens on each peak frame
- **exposure:** no black frames, no overbright or blown frames
- **flicker:** sudden frame-to-frame changes outside event windows

Exit 0 = PASS, 1 = FAIL. Run the relight check on `frames_comp`, not on a final with foreground rain or particles, because those change pixels outside the character.

**`check_matte_leak.py` caveat:** run it on `frames_comp` vs `frames_bg`. When the character is cut off by the bottom frame edge, its rectangular-box detector can flag a box touching the bottom edge on flash frames (in the proof of concept, frames 46 and 156), even though `outside max` and `perimeter max` are 0.0, i.e. nothing changed outside the silhouette. Interior rectangular details of the character art can also be flagged (seen on a half-size keyed-clip test). If `outside max = 0` and the flagged box lies inside the character or on the bottom edge, inspect the diff sheet before treating it as a leak.

Also make a contact sheet (`qa_sheet.sh` or `sheet_frames.py`) with calm frames and every peak frame.

## 7. Timings

Proof-of-concept storm shot, 1920x1080, 270 frames (9 s at 30 fps), 8-CPU Linux box without a GPU, SwiftShader:
- background render: about 1.7 s/frame per Chrome instance; **435 ms/frame effective with 4 workers** (117 s wall)
- character composite with foreground rain: about 100 ms/frame effective with 4 workers (27 s)
- **about 2.6 min end to end**, including both encodes
- low-resolution tests are much faster (960x540: about 0.3 s/frame)

## 8. Honest limits

- 2D shader skies and ridge silhouettes look flat under big 3D camera orbits or strong perspective moves. Keep camera moves small, or build real 3D geometry.
- A still cut-out stays a still: cloth and hair do not react to wind. Use a keyed i2v clip, or mesh/cloth deformation (animate-still-parts warps) for moving parts.
- Procedural clouds are noise, not simulated volumes; fine at anime stylization, less convincing when aiming for photorealism.
- Lightning bolts keep one shape through their decay; real bolts flicker and re-fork.
- Hand-tuned demo scenes can look richer than a generic pipeline. Judge the result on its own stills, not against a demo reel.
