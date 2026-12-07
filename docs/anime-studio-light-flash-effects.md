# Light flash effects

Tools: `remove_glow.py`, `add_flashes.py`, `measure_brightness.py` (below), `ping_pong_extend.py` (phone-screen skill).

## Recipe
1. **Generate a shot with one light event in it** ("a phone on the table lights up the room once"). The timing is loose but the light pattern is plausible.
2. **Dark base plate + light ratio map:**
   `remove_glow.py shot.mp4 -o dark.mp4 --ratio ratio.npy --dark-window 2.5,3.6 --dark-ref 3.4 --event-window 3.5,7`
   The dark window has no light; the event window holds the whole glow. The ratio map is blur(peak)/blur(dark), clipped 1–6, blurred so slight drift doesn't matter.
3. **Flashes at exact times:**
   `add_flashes.py dark.mp4 ratio.npy -o room.mp4 --peaks 8,12 --up 0.2 --hold 1.0 --down 0.2 --start-frame 0 --frames 360`
   `--peaks` = when FULL light starts (clip-relative). A tight flash: 0.2 s up, 1 s hold, 0.2 s down. Vary `--start-frame` when the same room repeats.
4. **Verify:** `measure_brightness.py room.mp4 [--start F --end F]` reports ramp-on, full and off per flash (expected for peak P: on ≈ P−0.167, full = P, off = P+1.208).

Caveats to tell the user: post flashes are multiplicative, so slightly flatter than a real glow; base-plate drift shows on repeats.

## Point lights (sparks, stars, magic motes)
Composite them as premultiplied additive Gaussians (core σ≈1.5–2 px plus a halo σ≈8–12 px at 35%), clip once at the end. Track moving subjects with a relative-threshold mask and connected components, not fixed thresholds. Measure with a local-region mean; frame YAVG barely moves.

## Local composites break scenes
Prefer, in order: generated in camera → a global grade or brightness change → a local overlay (last resort).
- Gradual darkness: smooth opacity ramp on a very soft mask, no visible steps.
- Flicker: drop GLOBAL brightness; never a visible geometric mask.
- Occlusion: never composite a glow over an area a subject crosses unless it is masked per frame. Check every local composite frame by frame.
- A lamp switching off: use a monotone global tone curve, `o = f*(1-off*(1-1/(1+10*y)))*(1-0.25*off)`, instead of keying the lamp (keying leaves a dark hole where its halo was). Better: generate it in camera.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/remove_glow.py`
- `$ANIME_STUDIO/tools/add_flashes.py`
- `$ANIME_STUDIO/tools/measure_brightness.py`
