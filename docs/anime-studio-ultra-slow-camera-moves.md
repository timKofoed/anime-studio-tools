# Ultra-slow camera moves (static plate + sub-pixel pan)

Tools: `subpixel_pan.py`, `measure_motion.py` (below), `chain_extensions.py` and `extract_last_frame.py` (anime-studio-generated-footage).

## Why
Measured with optical flow (median Lucas–Kanade feature displacement, px per frame at 848x480):

| Source | Pan speed (px/frame) |
|---|---|
| Normal generated pan | 0.65 average (piece 1 ≈ 0.13, pieces 2–3 ≈ 0.9, s.d. 0.35–0.4) |
| "very slow / barely moving" prompt | 1.37 (s.d. 0.24) |
| "slow steady slide" prompt | 1.19 |
| "nearly static, extremely slow drift" prompt | 0.05 (static) |
| Integer-pixel crop pan | visible 1-px stepping |

The generator jumps between "too fast and uneven" and "static". For 0.1–0.5 px/frame, generate static and move in post.

## Recipe
1. **Static plate:** "locked-off static camera, the camera does not move" plus the scene. Chain pieces if needed and note the join indices: `chain_extensions.py p1.mp4 p2.mp4 p3.mp4 -o plate.mp4 --frames 336`.
2. **Measure:** `measure_motion.py plate.mp4 --joins 145,289`. Residual drift ~0.05 px/frame (about 10 px over 14 s) is typical; a jump at a join is common (0.72 px measured at one join).
3. **Move:**
   `subpixel_pan.py plate.mp4 -o pan.mp4 --speed 0.2 --zoom 1.12 --start-offset 34 --cancel-drift --joins 145,289 --match-brightness --frames 336`
   - About 0.2 px/frame (4.8 px/s, ~67 px over 14 s; about 30% of a "slow" generated pan) reads as a slow drift.
   - Zoom 1.12 gives a ±51 px margin at 848 wide; both `start_offset` and the end position `start_offset − speed·frames` must stay inside it (e.g. +34 → −33; the script warns). `--zoom-end` for a slow push-in.
   - Drift cancellation integrates the plate's own motion, smooths it per piece (sigma 5 frames, split at the joins so a join jump is removed as a step) and subtracts it.
   - Brightness matching: per-frame gain = smoothed luma / luma (sigma 8); it took join exposure pops from about 1.0 to about 0.2 YAVG.
   - Bicubic warpAffine with float translation; never integer crops.
4. **Verify:** `measure_motion.py pan.mp4 --joins …` – mean near the target, small s.d., no spike at a join (a ±0.5 px spike means the join index is off by one).
   Reference result for `--speed 0.2`: mean −0.211 px/frame, s.d. 0.040, range −0.37..−0.08, 12-frame running mean −0.25..−0.19, join neighbourhoods −0.15..−0.29. The remaining spread was rain and sway noise in the measurement, not stepping.

Caveats: the zoom softens slightly; framing differs from any earlier moving version of the shot; it is a 2D move with no parallax, so keep it for slow pans and push-ins.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/subpixel_pan.py`
- `$ANIME_STUDIO/tools/measure_motion.py`
