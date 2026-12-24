# Recipe: composite a moving object along a planned path

Read this when the video model can't move an object correctly inside a busy shot: an arrow from a bow, a thrown sword or axe, a magic shot, a thrown stone. The character, enemy and background stay from the generated shot. The object is removed from that shot and added again along a path you define in JSON. Scripts check every step and list the frames that fail, so you only look at those frames plus the first, middle and last frame of the move.

Tools (`PY=$ANIME_STUDIO/envs/core/bin/python; T=$ANIME_STUDIO/tools`): `path_guide.py`, `key_object.py`, `composite_object.py`, `check_path_motion.py`, `check_composite.py`, plus `cutout.py` and `clean_plate.py` from the comic workflow. The path JSON format is in `$T/objpath.py`; there is an example in `examples/object_path_example.json`.

## 1. Plate and cut-outs
- **Plate:** the shot's first real frame, or the last frame before the object moves (`ffmpeg -i shot.mp4 -vf "select=eq(n\,86)" -frames:v 1 plate.png`).
- **Object sprite:** cut it from the plate with `cutout.py`. For thin or overlapped objects (arrows, blades), use GenerateImage with the plate as reference: "one single <object>, exact side view, on one flat uniform pure green (#00FF00) background, nothing else". Then key it with `$PY $T/key_object.py obj_green.png --out obj.png --trim`.
  - Use magenta (#FF00FF) when the object is green.
  - Characters and enemies only need cut-outs when they are re-animated themselves (anime-studio-animate-still-parts).

## 2. Path JSON
Coordinates are in shot pixels.
- `object`: `sprite`, `length_px` (the sprite's width in the shot), and `orient`:
  - `tangent` for arrows and bolts;
  - `spin` with `spin_deg_per_frame` for thrown axes and swords;
  - `fixed` for orbs.
- `path`, one of three presets:
  - `line` (start, end);
  - `bezier` (4 points; a curving magic shot);
  - `gravity` (start, velocity px/frame, gravity px/frame²; thrown things).
- `timing`: `start_frame`, `frames`, `ease`, and `first_frame_at_start`. Set `first_frame_at_start` to false for a release, so the object has already moved on the first frame.
- `end_mark`: where it must finish. It can be off-screen when the object exits the frame.
- Motion: `blur` (sub-frame samples, shutter) and `streak` (opacity, width, length in frames). Fast objects cross the frame in a few frames (see motion-and-effects.md).
- `remove`: the frames and the band to erase (`polyline` + `width_px`, optional `polygons`). `method` is `lama`, `telea` or `donor`.
- `removal_check`: `object_frame` is a frame where the old object is still visible.

Then run `$PY $T/path_guide.py path.json --plate plate.png --out guide.png --plan plan.json`. Look at `guide.png` once. It shows the sprite at rest, the path with one dot per frame, and the end mark. Check that the sprite sits exactly on the original object.

## 3. Animate the object. Procedural is the default.
- **Procedural (recommended):** `composite_object.py` moves the sprite along the path itself, with motion blur and a streak. It is exact, repeatable and fast, and it passes the path check by construction.
- **Generated (only for objects that must change shape: flames, a magic orb that pulses):**
  1. `path_guide.py --chroma 0,255,0 --clean-start start.png --clean-end end.png`.
  2. Run GenerateVideo with `image_path` start.png and a prompt naming the direction, the speed, "background stays flat pure green, no lines, no marks".
  3. `key_object.py clip.mp4 --out keyed/ --fit 1280x720`.
  4. `check_path_motion.py --video clip.mp4 --untimed`.
  5. If it passes, composite with `--layer keyed/ --layer-range a:b`, where a:b are the frames of the move; they are retimed onto `timing.frames`.

  Episode test (arrow), 3 attempts:
  - Guide image passed as a reference: the path was right, but the red guide line leaked into the clip (caught by colours_match_sprite). *(Contrast: in full-scene T2V with character sheets, a separate `make_gaze_guide.py` diagram ref did not leak arrows, though verified-still → I2V still won for locked mutual gaze — see `docs/anime-studio-grok-imagine-usage.md`.)*
  - First and last frames pinned: the green turned grey and the arrow snapped across (caught).
  - Image only: the arrow floated slowly, the original bug (caught by no_hanging).

  Never pass the guide drawing to the model as a reference.

## 4. Composite and remove the original
```
$PY $T/composite_object.py path.json --base shot.mp4 --out comp.mp4 --clean-out base_clean.mp4 \
    --layer-out layer/ --report comp.json [--grade 0.35]
```
- The model's own copy of the object is erased on `remove.frames`, so it isn't seen twice.
  - LaMa is the default. On 1280x720 with a CPU it takes about 15 s per frame, so use nohup.
  - Include the model's own streaks and speed lines in the band.
- `--grade` lowers the object's saturation to match a desaturated shot.
- Before the move, the base frames keep the original object at rest. The sprite takes over on `start_frame`.

## 5. Automatic checks (run all; don't reason about passing frames)
```
$PY $T/check_path_motion.py path.json --layer layer/ --out check_path.json                         # the rendered object
$PY $T/check_path_motion.py path.json --video comp.mp4 --reference base_clean.mp4 --out check_diff.json  # the pixels that actually changed
$PY $T/check_composite.py path.json --base shot.mp4 --clean base_clean.mp4 --comp comp.mp4 --layer layer/ --out check_comp.json
```

| Check | Fails when |
|---|---|
| `on_path_in_time`, `near_path` | the centroid is more than `tolerance_px` from the planned position or the path |
| `forward_only`, `no_hanging`, `reaches_end` | it moves backwards, hangs (less than `--min-step` px/frame), or doesn't reach the end mark / exit |
| `nothing_outside_the_move` | object pixels show before or after the move |
| `size_stable`, `colours_match_sprite` | the area jumps, or there are colours the sprite lacks (leaked guide marks, extra objects) |
| `removal` | the original object is still in the cleaned base. Elongated objects: straight-edge energy along the object's axis in the band, as a share of the object frame (arrow: about 0.86 before removal, 0.17–0.30 after; limit 0.35). Compact objects: masked template match |
| `removal_seam` | there is a visible edge on the patch border (gradient ratio > 1.6) |
| `halo` | the fringe has key-colour spill or a bright or dark outline |
| `scale_rotation` | the angle is off the plan, or the angle or length jumps between frames |

Every report has the same shape:
```
{"result": "PASS"|"FAIL", "checks": {"<name>": {"ok": true, ...}},
 "failing": [{"frame": 88, "check": "removal", "reason": "object-like line still in the band (0.41 ...)"}],
 "look_at": [87, 88, 90, 92]}
```
`look_at` lists the first, middle and last frames of the move plus every failing frame. Those are the only frames to inspect, at full resolution and cropped to the action. Fix the failing check (path, band, grade or timing) and re-run; don't argue a FAIL away.

## When to use which (summary)
For the decision between in-scene compositing and a cut to a tracking flight shot, see the decision rule at the top of motion-and-effects.md.

## Compositing onto live or rendered footage
- Decode or pipe the plate as lossless frames (PNG), never intermediate `.jpg`: JPEG blocking changes background pixels and hides or mimics faint matte leaks.
- Save the lossless pre-encode composite frames and run `$PY $T/check_matte_leak.py --comp pre/ --plate plate/ --diff-sheet leak.png`. It exits 1 and lists the frames where a faint rectangle, seam or alpha bleed changed the background. Do this before spending time on a video-review report of a "dark box": low-light compression blocking around a dark silhouette can look like one.
- After any alpha blur, zero residual alpha below a small floor (`key_composite.py --alpha-floor`, default 0.015) so feathering does not tint the keyed layer's rectangle.
- Handheld or walking footage: `$PY $T/track_wobble.py plate.mp4 --out wobble.json --mask-bottom-frac 0.2` tracks the camera from distant landmarks; offset the element by the cumulative track, then check `--verify-lockstep positions.json` (r ≥ 0.95).
