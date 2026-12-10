# Recipe: automatic lip-sync check (per section and on the final cut)

Read this when a dialogue shot has been warped (`warp_lipsync.py`) and before delivering any cut with dialogue.
Do not judge sync by eye or spend reasoning on it: run the script and act on its verdict.

## Run it
```bash
# after each warped shot (section): shot + its voice line at the plan's audio_offset
$PY $T/sync_check.py clip shots_ls/S18.mp4 --audio lines/C2.wav --offset 1.14
# every voiced shot of a scene, from scene.json (src + voice); writes work/sync/sections.json/.md
$PY $T/sync_check.py scene --config scene.json --out work/sync/sections
# the finished cut, again, automatically (same as assemble_scene.py --sync-check)
$PY $T/assemble_scene.py --config scene.json --output final/ep.mp4 --sync-check
```
Exit code 0 = pass, 1 = at least one fail, 2 = only `review`. Mark voice-over shots (speaker off screen) `"vo": true` in scene.json; they report `n/a`.

## Output: read only the failing list
Every run writes `<out>.failures.json` (also embedded in `<out>.json`) and prints a last line such as
`SYNC_CHECK FAIL: S18@91.75-99.17s  -> work/sync/sections.failures.json`. Format:
```json
{"overall": "pass|review|fail", "pass": false, "counts": {"approved": 2, "fail": 1},
 "failures": [{"id": "S18", "verdict": "fail", "reason": "audio is 0.42s (10 frames) before the mouth",
               "start_s": 91.75, "end_s": 99.167, "start_frame": 2202, "end_frame": 2380,
               "section_start_s": 91.0, "section_end_s": 100.083,
               "offset_s": 0.422, "r_peak": 0.78, "r_zero": 0.35, "suggested_offset": 0.74, "debug_jpg": "..."}]}
```
`start_s/end_s` and the frames are the speech inside the section, in the checked video's time (clip mode: in the clip). Only the listed shots
and ranges need attention; `pass: true` means nothing to look at. `--sync-check` on `assemble_scene.py` writes the same file as `<output>_sync.failures.json`.

## What it measures
- **Mouth:** anime-face cascade (lbpcascade_animeface, MIT, downloaded by setup) gives a face window; per-frame motion
  in 20/32 px cells there (camera motion removed by phase correlation). The mouth cell is chosen on the shot's
  *un-warped generator clip with its own audio at lag 0* (path from `<shot>_plan.json`), where mouth and voice are in
  sync by construction. Without that reference it auto-locates (marked `auto`, trusted less).
- **Speech:** 250-4000 Hz loudness per video frame from the **dialogue stem** (voice WAV at its scene.json offset).
  SFX and music in a full mix fool envelopes and Whisper, so `--video` mode uses the stem and separately checks that
  the mix carries the stem at the same time (`mix_vs_stem_s`; off by more than the tolerance = fail).
  `--audio mix` forces the cut's own mix.
- **Offset:** Pearson cross-correlation over +-1.5 s. `offset_s > 0` = sound before the mouth.

## Verdicts (defaults)
| verdict | rule |
|---|---|
| approved | abs(offset) <= 0.125 s (3 frames) and peak r >= 0.3 |
| fail | abs(offset) > 0.125 s, r >= 0.3, peak at least 0.1 above r at zero lag, confidence >= 0.3 |
| review | weak/ambiguous (short line < 1 s, mouth not reliably located, offset not clearly better than zero). Not approved: look or re-warp |
| n/a | no speech, or `"vo": true` |
Tune with `--tol`, `--min-r`. `--debug-dir` saves a frame per section with the chosen mouth box: open it when a result is surprising.

## When a section fails
1. The usual cause is the spans fed to `warp_lipsync.py`: use `phrase_spans.py` **snapped** spans for both clip and
   line, and pass **every** phrase pair, not one first-to-last span. Whisper word starts in generated clips ran
   0.35-0.45 s early; mixing them with loudness spans for the line put the voice ahead of the mouth.
2. Re-warp, re-check. If two span variants exist (a pause the take has but the clip lacks), try both and keep the
   one the checker approves with rates nearest 1.0.
3. A residual under ~0.3 s: the report suggests a voice `offset` (`suggested_offset` = current offset + measured offset; positive offset = audio too early, so the voice moves later); move the voice, re-check. Make sure offset + line length still fits the shot.
4. Still failing: pick another take or regenerate the shot.

## Measured (episode 1, 24 fps)
- Generator clips with their own audio: all approved (offsets -0.06..+0.03 s).
- Campfire shots before the fix: +0.51, +0.42, -0.32, +0.39 s (fail); after per-phrase snapped spans (and S19's voice moved 0.10 s
  earlier, as suggested): -0.07, 0.00, -0.03, -0.02 s on the re-assembled cut (approved).
- Three approved shots with their audio shifted +0.5/-0.5 s: measured -0.51/+0.49, -0.52/+0.47, -0.55/+0.43 s (all
  fail). Shifted +0.25 s: -0.27 and -0.30 s (fail), -0.22 s (`review`).
- About 4-8 s of CPU per shot section.

## Limits
Measures timing, not mouth shapes (vowel visemes need their own check). Needs at least ~1 s of speech. A speaker in
profile, behind a mask that hides the jaw, or two people talking in one shot can give `review`. Large zooms during a
line weaken the cell track.

Wide shots with the speaker small or masked (e.g. S29 of episode 1) cannot be measured: the check says `review: mouth not reliably located` instead of guessing.
A `review` on a very short line (a gasp under 1 s) is the same: confirm by eye on that range only.
