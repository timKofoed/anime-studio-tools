# Ultra-slow camera moves (static plate + sub-pixel pan)

Tools: `subpixel_pan.py`, `measure_motion.py` (below), `chain_extensions.py` and `extract_last_frame.py` (anime-studio-generated-footage).

## Why
Measured with optical flow (px/frame at 848x480): a normal generated pan 0.65 (uneven), "very slow" prompts 1.2–1.4, "nearly static" 0.05, integer-pixel crops step visibly. The generator jumps between too fast and static. For 0.1–0.5 px/frame, generate static and move in post.

## Recipe
1. **Static plate:** "locked-off static camera, the camera does not move" plus the scene. Chain pieces if needed and note the join indices: `chain_extensions.py p1.mp4 p2.mp4 p3.mp4 -o plate.mp4 --frames 336`.
2. **Measure:** `measure_motion.py plate.mp4 --joins 145,289`. Residual drift ~0.05 px/frame is typical; a jump at a join is common.
3. **Move:**
   `subpixel_pan.py plate.mp4 -o pan.mp4 --speed 0.2 --zoom 1.12 --start-offset 34 --cancel-drift --joins 145,289 --match-brightness --frames 336`
   - About 0.2 px/frame (4.8 px/s) reads as a slow drift.
   - Zoom 1.12 gives a ±51 px margin at 848 wide; start and end positions must stay inside it (the script warns). `--zoom-end` for a slow push-in.
   - Drift cancellation subtracts the plate's own smoothed motion, split at the joins.
   - Brightness matching removes exposure pops at joins.
   - Bicubic warpAffine with float translation; never integer crops.
4. **Verify:** `measure_motion.py pan.mp4 --joins …` – mean near the target, small s.d., no spike at a join (a ±0.5 px spike means the join index is off by one).

Caveats: the zoom softens slightly; it is a 2D move with no parallax, so keep it for slow pans and push-ins.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/subpixel_pan.py`
- `$ANIME_STUDIO/tools/measure_motion.py`
