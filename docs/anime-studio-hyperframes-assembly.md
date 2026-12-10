# HyperFrames assembly

HyperFrames (Apache-2.0, https://github.com/heygen-com/hyperframes) renders an HTML composition (GSAP animations) to video in headless Chrome. In a test it matched an ffmpeg build frame for frame, ran about 2.5x faster, and gave far better typography. Use it for timing, text, end cards, variants and audio. Do pixel work (grades, freeze stills, flashes on footage) in Python/ffmpeg first. GSAP is under its standard no-charge licence, commercial use allowed (https://gsap.com/community/standard-license/).

## Setup (no sudo)
`bash $ANIME_STUDIO/tools/setup_envs.sh --hf` installs Node 22.23.4 into `$ANIME_STUDIO/node22` and pins HyperFrames 0.8.185 + gsap 3.15.0 in `$ANIME_STUDIO/hf` (exact top-level pins; releases are near-daily, so keep the pin). It disables telemetry. Then:
```bash
export PATH=$ANIME_STUDIO/node22/bin:$PATH; HF=$ANIME_STUDIO/hf/node_modules/.bin/hyperframes
```
It uses the system Chrome (`/usr/bin/google-chrome`) in screenshot mode if no chrome-headless-shell is installed; that worked. Copy `gsap.min.js` from `$ANIME_STUDIO/hf/node_modules/gsap/dist/` into the project's `assets/`: network fetches during a render are forbidden.

## Authoring
- Project folder: `index.html`, `assets/` (clips, stills, audio, gsap.min.js) and `hyperframes.json` containing `{ "paths": { "assets": "assets" } }`.
- Generate `index.html` from a frame table with `hf_gen.py edit.json -o index.html`, not by hand (`data-fps="24"` on the root).
- **Rounding rule:** times are in seconds. Every `data-start`/`data-duration` = frame/fps ROUNDED DOWN to 6 decimals; every `data-media-start` = in/fps + 0.0001 s. Plain rounding put 5 of 14 cuts one source frame early with a duplicate frame. `hf_gen.py` does this.
- A clip is visible over [start, start+duration). A fade that must be complete on the last frame N−1 finishes at (N−1)/fps (`fade_out_frames` does it).
- No CSS filters on footage (lint rule): pre-grade. Don't animate letter-spacing; animate scale, position, opacity.
- Variable text: composition variables, `--variables '{"title":"…"}'`, or a batch file for many variants.
- Keep it a single-file composition; mismatched ids in sub-compositions stalled 45 s per scene.

## Render and verify
```bash
$HF check --json .                      # must report ok
$HF render . -o renders/cut.mp4 --fps 24 --quality delivery
```
Ignore the desktop-app upsell line. Encode a mobile copy with ffmpeg (540p, CRF 28, `-movflags +faststart`). Web fonts used in text (e.g. a pixel font) go into the project's `assets/` as files. Then (anime-studio-shot-qa): ffprobe frame count = planned total; last frame black if faded; `source_match.py` with offset 0 everywhere (contact sheets do not reveal one-frame offsets); `cut_detect.py` at planned frames; `audio_sync.py` lag 0.

Test (Dec 2026): a 120-frame composition (5 s of the rooftop scene from frame 72, a title with a GSAP ease, 12-frame fade) – `check` ok, render 7.8 s, 120 frames, source_match all offsets 0 and no duplicate frames.

## Example and tool
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/hf_gen.py`
Examples:
- `$ANIME_STUDIO/examples/hf_edit.json`
