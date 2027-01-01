# Shot and cut QA

**One gate:** `$PY $T/qa_gate.py --config scene.json --video final.mp4 --out work/qa/final` (or `assemble_scene.py --qa`) runs every check below plus sync, viseme and composite checks, the SFX cue sheet and the dialogue stem, and writes `<out>.json` with a flat `look_at` list ({start_frame, end_frame, time_s, check, reason}); exit 0 pass, 1 fail, 2 review. Run it on every section and the final cut; thresholds, scene.json keys and what to do with each flag: `docs/recipes/qa-gate.md`.

Scripts first, then reasoning: every check below prints pass or fail and lists the exact failing frames or shots (most also write a `*.failures.json` or `look_at` list). Read only those; do not step through a whole cut by eye. A new automatic step ships with its checker.

Measure first, then look. A delivery note reports measured numbers, not intentions. Below, `PY=$ANIME_STUDIO/envs/core/bin/python; T=$ANIME_STUDIO/tools`.

## Look at the clips
- Contact sheet, every 8th frame, labelled with the source frame (labels need ffmpeg's drawtext; some static builds lack it, then the sheet is unlabelled):
  `bash $ANIME_STUDIO/tools/qa_sheet.sh shots/s1.mp4 work/sheet_s1.png 8`
- Chosen frames with labels at true brightness (OpenCV, no drawtext needed):
  `$PY $T/sheet_frames.py work/sheet.png shots/s1.mp4:0,24,48,72,96,120`
- Use a new filename for every re-render: re-reading the same image path can show a cached image.
- Then step through the used range at full resolution, the first and last ~24 frames hardest (anime-studio-generated-footage checklist).

For a long cut, make one contact sheet per 9 shots (3 frames each: start, middle, end) and read them all; this caught a costume change in one spell shot.

## Physical actions
For every shot with a projectile, throw, strike, fall or effect, step through the action frames at full resolution, cropped to the action (`ffmpeg -i shot.mp4 -vf "select='between(n\,A\,B)',crop=W:H:X:Y,tile=3x3" -frames:v 1 act.png`). Fail the shot if:
- the projectile does not start where it is held (nocked arrow, hand, muzzle, palm) or appears elsewhere first;
- it moves slowly, floats or drifts instead of leaving within a few frames;
- it travels the wrong way (backwards, off the aim line, flips screen direction across a cut);
- something falls without accelerating, hangs in the air, or rises without a cause;
- there is no anticipation before or follow-through after (string, cloth, hair, recoil), or extra copies of the object appear.
Fixes: `docs/recipes/motion-and-effects.md`. For a composited object run `check_path_motion.py` and `check_composite.py` (`docs/recipes/object-compositing.md`); they list the failing frames and a `look_at` list, so you only inspect those frames.

## Check every clip as it comes back
`$PY $T/check_shots.py --shotlist shotlist.json --out work/check_shots` (or `--clips shots/*.mp4 --kind action`): length against the shot, speech in dialogue clips (< 0.3 s fails), a face in dialogue clips, and drift inside the clip (torso skin share rising = costume opening up, palette jump, distance from the character sheet). Outliers are flagged with frame ranges; regenerate a flagged clip rather than cutting around it. Exit 0 / 2 review / 1 fail.

## After the gate
- `$PY $T/qa_autofix.py --scene scene.json --qa renders/cut_qa.json --out scene_fixed.json --assemble renders/cut_fixed.mp4` applies only mechanical fixes (cut fades for clicks at cuts, `declick` ranges, frozen-tail trims when the voice still fits, SFX ducking or gain for true peak, small sync nudges) and lists the rest in `scene_fixed.json.autofix.json`.
- `$PY $T/delivery_note.py --scene scene.json --qa renders/cut_qa.json --video renders/cut.mp4 --out renders/cut_delivery --shotlist shotlist.json --credits 'takes/*.jsonl'` writes the delivery note (file facts, loudness, open items with time codes, shot map, lines, cues, credits).
- The gate's `sfx_picture` check wants a motion event within ±3 frames of every `hard` SFX cue; mark off-screen sounds `"picture": false`.

## Measure the cut
| Check | Command | Pass |
|---|---|---|
| Frame count, fps, black last frame | `$PY $T/frame_check.py final.mp4 --expect-frames 263 --expect-fps 24 --black-last` | exit 0 |
| Cuts at planned frames | `$PY $T/cut_detect.py final.mp4 --expect 72,175 --tol 0` | exit 0 (a white flash shows as two cuts) |
| Timed overlay/screen/light events | `$PY $T/pixel_diff.py final.mp4 --region x,y,w,h --expect 48,96` | exit 0 |
| Source frames (no one-frame slips or duplicates) | `$PY $T/source_match.py final.mp4 segments.json --range 3` | every offset 0, no duplicates |
| Audio vs reference song | `$PY $T/audio_sync.py final.mp4 song.wav --song-start 0 --windows 1,10,20` | lag 0 |
| Silences, fades, dead stops | `$PY $T/silence_check.py final.mp4 --noise -35 --min 0.3 --rms-at 250,258,262` | RMS falls into the fade |
| Spoken lines | `$PY $T/transcribe_check.py final.mp4 --config scene.json` | every line a HIT |
| Lip sync (runs per section and on the final cut; see `docs/recipes/sync-check.md`) | `$PY $T/sync_check.py scene --config scene.json --video final.mp4 --out work/sync/final` | no `fail`/`review` |
| Locomotion / foot-slip | `$PY $T/check_locomotion.py --video shots/s5.mp4 --mode run|walk|fly|zero_g --out work/qa/s5_loc` | no `AIR_RUNNING`, `FOOT_SLIP`, or `AIR_RUNNING_IN_FLIGHT`; inspect `*_locomotion_sheet.png` (equal-scale foot vs ground arrows) |
| Auto ground-speed match | `$PY $T/match_ground_speed.py --fg run_fg.mov --bg floor.png --out shots/s5.mp4 --verify` | `--fg` MUST have a transparent alpha background or clean solid/near-solid chroma backdrop (baked-in scenes fail gracefully with exit 2 and never touch `--out`) |
| Eye-line / gaze contact | `$PY $T/check_gaze.py --video shots/s9.mp4 --mode mutual|target|camera --out work/qa/s9_gaze` | guidelines land in eye-band (no `LOOKING_AT_CHIN` / `LOOKING_AT_HAIR`); inspect `*_gaze_sheet.png` |
| Matte / box leak of a composite | `$PY $T/check_matte_leak.py --comp pre/ --plate plate/ [--diff-sheet d.png]` (encoded MP4: add `--allow-codec-noise`) | exit 0; failing frames listed |
| Handheld camera wobble lockstep | `$PY $T/track_wobble.py plate.mp4 --out wobble.json --mask-bottom-frac 0.2`, then `--track wobble.json --verify-lockstep positions.json` | r(dx), r(dy) ≥ 0.95 |
| Loudness | `ffmpeg -i final.mp4 -af ebur128=peak=true -f null -` | about −16 to −14 LUFS for online video, true peak ≤ −1 dB |

`segments.json` for source_match: `{"segments": [{"start": 0, "frames": 120, "src": "assets/scene.mp4", "in": 72}], "skip": [[0, 48]]}` (skip ranges where titles or fades cover the picture). Contact sheets do NOT reveal one-frame offsets; source matching does.

## Test results this skill was built on
Rooftop example: frame_check PASS (263 frames, black last frame), cut_detect PASS (72, 175), transcribe_check both lines HIT, source_match on a HyperFrames render all 60 checked frames at offset 0, no duplicates.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/_vq.py`
- `$ANIME_STUDIO/tools/frame_check.py`
- `$ANIME_STUDIO/tools/cut_detect.py`
- `$ANIME_STUDIO/tools/pixel_diff.py`
- `$ANIME_STUDIO/tools/source_match.py`
- `$ANIME_STUDIO/tools/audio_sync.py`
- `$ANIME_STUDIO/tools/qa_gate.py` (runs every check and merges them into one `look_at` list; recipe qa-gate)
- `$ANIME_STUDIO/tools/sync_check.py` (lips vs audio per shot; recipe sync-check)
- `$ANIME_STUDIO/tools/check_path_motion.py`, `check_composite.py` (composited objects; recipe object-compositing)
- `$ANIME_STUDIO/tools/silence_check.py`
- `$ANIME_STUDIO/tools/sheet_frames.py`
- `$ANIME_STUDIO/tools/qa_sheet.sh`
- `$ANIME_STUDIO/tools/check_shots.py` (each new clip: length, speech, face, costume/character drift, plus optional locomotion & gaze)
- `$ANIME_STUDIO/tools/check_locomotion.py` (MediaPipe Pose Landmarker stance-phase foot tracker + phase-correlation/template-match ground velocity; `run`, `walk`, `fly`, `zero_g` — flags `AIR_RUNNING`, `FOOT_SLIP` with signed `slip_px` / `recommended_bg_speed_multiplier`, and `AIR_RUNNING_IN_FLIGHT`)
- `$ANIME_STUDIO/tools/match_ground_speed.py` (deterministic 1:1 background speed-matcher for separated runner clips; requires a transparent RGBA background or clean solid/near-solid chroma backdrop — rejects baked-in textured scenes with exit 2 without creating or modifying `--out`)
- `$ANIME_STUDIO/tools/check_gaze.py` (MediaPipe Face Landmarker + anime eyelash/iris detector; back-eye-corner → pupil sight-lines for `mutual`, `target`, `camera`)
- `$ANIME_STUDIO/tools/make_gaze_guide.py` (optional separate visual-instruction reference diagram for steering eye-level staging; never use as `image_path`)
- `$ANIME_STUDIO/tools/check_matte_leak.py` (composite vs plate: ROI perimeter diff, low-frequency step and rectangular-box detection; proves or disproves a faint box/matte leak on lossless pre-encode frames)
- `$ANIME_STUDIO/tools/track_wobble.py` (handheld camera wobble from distant landmarks via LK flow + RANSAC affine; `--verify-lockstep` checks a composited element follows it)
- `$ANIME_STUDIO/tools/qa_autofix.py` (mechanical fixes from a gate report, one re-assembly)
- `$ANIME_STUDIO/tools/delivery_note.py` (delivery note from the gate report, scene and cost logs)
- `$ANIME_STUDIO/tools/check_code_render.py` (code-rendered shots: flash timing vs `cues.json` to the exact frame, character relight, exposure, calm-window flicker, frame count and duration; lists failing frames)
