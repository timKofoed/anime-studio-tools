# Changelog

## Unreleased (code-rendered shots)

- `render_code_frames.mjs` (new): deterministic offline frame renderer. Drives headless Chrome over the DevTools protocol with Node's built-in WebSocket (no npm packages), calls the page's `window.renderFrame(frame)` per frame index, passes `--cues` as `window.CUES` and the size as `window.RENDER`, and writes lossless PNG frames plus `render_stats.json`. Options: `--frames`, `--range A:B`, `--workers N`, `--width/--height`, `--chrome`/`CHROME_BIN`, `--gpu` (Metal on macOS; default is software SwiftShader for GPU-less Linux). Fails on page errors, a missing `renderFrame`, or wrong frame size.
- `beats_to_cues.py` (new): builds `cues.json` from `analyze_song.py` output (beats, bars or onsets) or explicit song times (`--at`), for a song slice (`--start`, `--duration`), snapped to exact frames with the snap error reported; per-event overrides with `--set IDX:KEY=VAL`.
- `cue_relight_composite.py` (new): composites an RGBA still cut-out (optional push-in, drift, breathing) or an RGBA keyed-clip frame sequence onto code-rendered background frames, and relights the character from the same `cues.json` (ambient grade, passive rim, event lift and directional rim facing the event, self-lit areas kept). Writes the character-only composite for `check_matte_leak.py`, and optionally a final with foreground layers (`--fg-rain`, `--fg-frames`). Pixels with alpha 0 stay exact background copies.
- `check_code_render.py` (new): QA gate for code-rendered shots: frame count/size and optional MP4 duration, flash and restrike timing vs `cues.json` to the exact frame, character relight on peak frames (`--background`), black/overbright/blown frames, and sudden changes outside event windows; lists the exact failing frames, exit 1 on FAIL.
- Examples: `examples/storm_scene.html` and `examples/storm_cues.json`, the night storm sky with beat-locked lightning from the proof of concept (background frames match the proof of concept; 1 of 270 frames differs by 1 level).
- Recipe `docs/recipes/code-rendered-shots.md` (new): code vs AI video decision table, comic-book / motion-comic mode, deterministic runner, beats → cues → uniforms and character relight, anime/manhwa look tips, QA gate with the `check_matte_leak.py` bottom-edge false positive, timings and honest limits. Linked from `docs/recipes/README.md`, `anime-studio-light-flash-effects` and `anime-studio-animate-still-parts`.
- `smoke_test.sh`: add one end-to-end test of the new tools at 320x180 (cues from beats, 90 frames rendered twice with different worker counts and compared byte for byte, composite, checker PASS, and checker FAIL naming a missing frame and a flicker frame); skipped if Node or Chrome is missing.

## Unreleased (matte-leak QA & handheld wobble tracker)

- `key_composite.py`: add a post-blur alpha noise-floor crunch (`--alpha-floor`, default `0.015`, smoothstep ramp up to `0.12`) so edge feathering cannot spread tiny residual alpha back into the keyed background and tint its rectangle on dark plates; keep pixels with `alpha == 0` as exact copies of the background, round (not truncate) the 8-bit output, and add `--frames-dir` to save lossless pre-encode PNG frames for `check_matte_leak.py`.
- `check_matte_leak.py` (new): deterministic composite-vs-plate check. Auto-detects the changed ROI, skips perimeter sides clipped by frame borders, reports raw perimeter max/mean diff, the signed low-frequency perimeter step and outside-ROI diff, and detects faint rectangular box leaks from straight axis-aligned step edges (solid rectangular objects are not flagged). `--allow-codec-noise` for encoded MP4s, `--diff-sheet` writes a x10 diff strip, `--json` writes the report; exit 0 PASS, 1 FAIL with the failing frames listed.
- `track_wobble.py` (new): handheld camera wobble track from static landmarks (forward-backward Lucas-Kanade flow + RANSAC partial affine), with `--mask-bottom-frac`, `--mask-top-frac` and `--mask-box` to exclude close foreground parallax; JSON track (`dx`, `dy`, `dtheta`, cumulative values, inliers, residuals, walking-bob component) and `--plot`. `--verify-lockstep positions.json` checks that a composited element follows the camera (Pearson r, `--min-corr` default `0.95`, exit 1 below).
- Docs: lossless plate frames (never intermediate `.jpg`) for compositing, run `check_matte_leak.py` on pre-encode frames before trusting a review report of a box artifact, and `track_wobble.py` for handheld footage (`anime-studio-animate-still-parts`, `anime-studio-shot-qa`, recipe `object-compositing`).
- `smoke_test.sh`: add offline functional tests for the alpha crunch and exact pass-through, `check_matte_leak.py` PASS/FAIL (including a solid rectangular object that must pass) and `track_wobble.py` recovery + lockstep PASS/FAIL (47/47 PASS).

## Unreleased (P2 resilience, MediaPipe tests & diagnostic report refresh)

- `animate_parts.py`: store per-element `ember_states` keyed by element index (preventing multi-ember overwrite), drive a loop-safe ambient pulse when `glow` is used without `fire`, and automatically pad odd panel dimensions to even sizes for `libx264` `yuv420p`.
- `build_scene.py`: replace `int(duration * fps)` frame estimation with exact `ffprobe` `nb_read_frames` / `nb_frames` counting (falling back to `round(duration * fps)` only when absent) so 24 fps fractional-duration shots never drift by 1 frame.
- `assemble_timeline.py`: include `ok` boolean in the verification report JSON and cover both clean (`exit 0`) and `MISMATCH` (`exit 1`) paths in `smoke_test.sh`.
- `audio_sync.py`: clamp `-ss` to `max(0.0, ...)` near `t=0` (with exact zero-lag offset compensation) and replace the O(N·L) Python correlation loop with vectorized FFT normalized cross-correlation.
- `measure_brightness.py`: replace deprecated `tempfile.mktemp()` with `tempfile.TemporaryDirectory()`.
- `split_panels.py`: add explicit `if img is None: sys.exit(...)` check after `cv2.imread()` for a clean error on missing/unreadable pages.
- `README.md` & `install.sh`: remove stale `v1.3` / `anime-studio-tools-1.2` hardcoded version pins.
- `smoke_test.sh`: add offline functional tests for `animate_parts.py`, `assemble_timeline.py`, `audio_sync.py`, `measure_brightness.py`, `split_panels.py`, and real MediaPipe Pose (`pose_landmarker_lite.task`) & Face (`face_landmarker.task`) model initialization + inference; drop redundant `--help` checks for newly functionally tested CLIs (44/44 PASS in 51.60 s).
- `docs/tools-diagnostic-report.html`: refreshed for the post-P0/P1/P2 codebase with live static metadata (78 files, 11,473 LOC, 33/75 functional test coverage) and updated Risk Register (14/15 Resolved, 1 Open).

## Unreleased (P1 accuracy & autonomy hardening)

- `cutout.py`: preserve BiRefNet's soft anti-aliased alpha inside kept components instead of binarizing kept pixels to `255`; add `--keep-all` and `--min-area-frac` (default `1.0`, backwards-compatible largest-only) so disconnected accessories/parts can be retained when needed.
- `check_shots.py`: add absolute Bhattacharyya-distance fallback thresholds (`palette_abs = 0.65`, `ref_abs = 0.75`, overridable via `--set`) so `ref` and `palette` drift checks still catch obvious mismatches on short scenes/trailers with `< 5` shots instead of silently setting `z = 0`; also resolve `lbpcascade_animeface.xml` via `$ANIME_STUDIO/models` and `/workspace/anime-studio/models`, and release `VideoCapture` in `try/finally`.
- `clean_plate.py`: resolve default `--model` across `$ANIME_STUDIO/models/big-lama.pt`, `<script_dir>/../models/big-lama.pt`, `/workspace/anime-studio/models/big-lama.pt`, and `./big-lama.pt`; replace hard binary outside-hole pasting with a Gaussian-feathered boundary blend (`--feather`, default `5` px; `0` for hard edge).
- `el_api.py`: add exponential-backoff retries (honoring numeric `Retry-After` when present) for transient HTTP 5xx (`500, 502, 503, 504`) and `requests.RequestException` alongside HTTP `429`, keeping `ELEVENLABS_API_KEY` scrubbing intact on all error paths.
- `transcribe_check.py` & `tts_batch.py`: make word normalization Unicode-aware (`NFC` + `[^\w']+|_+`) so accented/non-ASCII dialogue is preserved; replace bag-of-words `set()` scoring with order- and multiplicity-aware word LCS coverage; support `--language auto` in `transcribe_check.py` and configurable `--language` (plus line/character/shotlist `language` passthrough) in `tts_batch.py`.
- `shotlist.py` & `examples/shotlist_example.json`: align stale `eleven_v3` schema/example model references to `eleven_v4` (matching `el_tts.py` and `tts_batch.py`).
- `smoke_test.sh`: add lean offline functional tests for all P1 fixes (`cutout.py` soft alpha & component filtering, `clean_plate.py` default model resolution & feathered seam blend, `check_shots.py` `< 5`-shot fallback, `el_api.py` 503 retry & key scrubbing, `transcribe_check.py` Unicode + LCS scoring) and drop redundant `--help` checks for newly functionally tested CLIs (39/39 PASS).

## Unreleased (P0 hardening & test-suite optimization)

- `key_composite.py`: compute `chroma_alpha()` on the raw resized foreground *before* `despill()` so green-screen backdrops actually key out instead of evaluating `alpha = 1.0` everywhere; release `VideoCapture` in `try/finally`.
- `qa_autofix.py`: replace the hardcoded `left_for_review` check tuple with dynamic iteration over all non-passing `qa_gate` checks not auto-fixed so `locomotion`, `gaze`, and any future checks are never silently dropped.
- `mvlib.py`: capture `ffmpeg` stderr and raise `RuntimeError` in `Writer.close()` on non-zero exit codes; release `cv2.VideoCapture` via `try/finally` in `read_frames()` and `iter_frames()`; guard empty optical-flow point arrays in `flow_dx()` so it returns finite `0.0` instead of `NaN`.
- `warp_lipsync.py`: guard `ko[i + 1] == ko[i]` when computing segment rates so a phrase starting at `0.00 s` never triggers `ZeroDivisionError`; release `VideoCapture` cleanly.
- `run_episode.sh`: replace GNU `date +%s.%N` with portable Python `time.time()` timing (macOS + Linux), auto-detect `$ANIME_STUDIO/envs/core/bin/python`, and remove `eval()` in `jq_()` (safe dotted-key lookup with `$SL` passed via `sys.argv`).
- `smoke_test.sh`: pruned redundant checks (`ffmpeg+ffprobe+libx264`, duplicate `LaMa weight loads`, duplicate `make_sfx.py` command-provider test, `qa_gate fixtures` existence check, `probe a test clip`, and 9/11 already-exercised packages in `core imports`), replaced sequential 60-process `--help` loop with single-process `py_compile` across all scripts + parallel `--help` only on non-functionally-tested CLIs, and added high-signal functional regression tests for `key_composite.py`, `warp_lipsync.py`, `mvlib.py`, `qa_autofix.py`, `run_episode.sh`, and `match_ground_speed.py` (35/35 PASS in 38.0 s vs. 50.2 s baseline, -24.3%).

## Unreleased (foot-slip QA & auto ground-speed matching)

- `check_locomotion.py`: upgraded `run`/`walk` modes to track stance-phase planted-foot velocity (`foot_dx_px`) against Hanning-windowed phase-correlation + sub-pixel template-matched ground strip velocity (`ground_dx_px`) every frame at native resolution, flagging `FOOT_SLIP` with signed `slip_px`, `speed_ratio`, `measured_stance_speed_px_per_frame`, and `recommended_bg_speed_multiplier`, plus equal-scale foot vs. ground arrows on the contact sheet.
- `match_ground_speed.py`: new deterministic compositor that auto-detects a separated runner's stance-phase speed and scrolls a tileable ground background (plus optional `--bg-far` parallax layer) 1:1 with zero manual speed input and optional `--verify`. Enforces a strict separate-character safeguard: accepts true transparent RGBA or a verified solid/near-solid chroma/matte backdrop (with spill suppression), and rejects baked-in textured scenes gracefully (exit 2) without creating or modifying `--out`.
- `smoke_test.sh`: added `match_ground_speed.py` `--help` and baked-in scene rejection safeguard test.


## Unreleased

Visual QA evals for character locomotion and eye-line gaze contact. Synced from the Comic to Anime Studio bundle.

- New tools:
  - `check_locomotion.py`: validates foot-ground surface support and planted-foot velocity vs ground optical flow (`run` / `walk`, flagging `AIR_RUNNING` and `FOOT_SLIDE`), and flags cyclic running legs in flight/zero-G (`fly` / `zero_g`, `AIR_RUNNING_IN_FLIGHT`); emits JSON, Markdown, and an annotated 2x3 diagnostic contact sheet (`*_locomotion_sheet.png`).
  - `check_gaze.py`: composites a temporary diagnostic guideline from each eye base through the pupil across the frame for `mutual`, `target`, and `camera` modes; flags `LOOKING_AT_CHIN`, `LOOKING_AT_HAIR`, and `GAZE_MISS` with vertical offset and angle, and always emits an annotated contact sheet (`*_gaze_sheet.png`).
- Integration:
  - `shotlist.py` validates optional per-shot `locomotion` and `gaze` declarations; `build_scene.py` forwards them into `scene.json`.
  - `check_shots.py` and `qa_gate.py` auto-run `check_locomotion.py` and `check_gaze.py` when declared on a shot.
  - `smoke_test.sh` adds self-tests for both new checkers.

## v1.4

Automation: one `shotlist.json` drives the whole scripted pipeline; checkers flag exact frames; mechanical QA fixes are applied automatically. Synced from the Comic to Anime Studio bundle.

- New tools:
  - `run_episode.sh`: runs every scripted step from `shotlist.json` (validate, refs, prompts, clip check, TTS, lip-sync, scene, rough cut, SFX spotting/stem, cut + gate, auto-fix, delivery note) with `work/progress.json`, done-stamps, `--from/--only/--force/--list/--dry-run`; stops (exit 3) only where a person is needed.
  - `shotlist.py`: shotlist schema (`validate`), GenerateVideo prompts with `<IMAGE_n>` reference paths filled from shot fields (`prompts`), line list (`lines`).
  - `auto_lipsync.py`: per dialogue shot, span candidates → `warp_lipsync` → `sync_check` → offset nudge → best candidate; short lines fall back to the phrase-anchored offset; avoids voice peaks on hard SFX cues.
  - `build_scene.py`: shotlist + lip-sync results → `scene.json` and a crossfaded ambience bed; checks voice fit and source frames.
  - `tts_batch.py`: missing lines only: ElevenLabs takes, `prep_line`, Whisper word check; `--dry-run` counts characters.
  - `spot_sfx.py`: SFX cue proposals from camera-compensated picture motion (onsets, peaks, impacts, cuts, flashes), anchored to shot + frame; `compare` scores proposals against a cue sheet.
  - `check_shots.py`: each new clip: length, speech, face, costume/palette/reference drift with frame ranges.
  - `check_plates.py`: viseme plates: missing, pose, jaw redraw, no change, duplicates; lists the plates to regenerate.
  - `check_refs.py`: reference sheets and cut-outs: alpha, halo, palette match, aspect, undefined characters/settings.
  - `qa_autofix.py`: applies the gate's mechanical fixes (cut fades, declick ranges, frozen-tail trims, SFX ducking for true peak, small sync nudges) and re-assembles once.
  - `delivery_note.py`: delivery note from the gate report, scene, shotlist and cost logs.
- `qa_gate.py`: SFX cues anchored to `shot` + `frame`; new `sfx_picture` check (every hard cue on a picture motion event within ±3 frames); short lines get a wide re-check on their own stretch of the dialogue stem.
- `assemble_scene.py`: `cut_fade_ms` (fades at every join) and `declick` time ranges.
- `make_sfx.py`: cues anchored to `shot` + `frame` (`--scene`), `stem --duck-db` ducks the stem under dialogue; `duration` may come from the scene.
- `smoke_test.sh`: offline self-checks for the new tools (synthetic clips, plates, refs, cue anchors and ducking, auto-fix, delivery note).
- Docs: new recipe `automation.md`; `qa-gate`, `sfx-foley`, `lipsync-visemes` updated; example `examples/shotlist_example.json`.

- Install pin: the docs pin `v1.4` (literal tag in the clone, tarball URL and pin lines). Only the curl fallback's `mv` is version-free: it unpacks into an empty temp dir (`tmp=$(mktemp -d)`, `tar -xz -C "$tmp"`) and moves `"$tmp"/anime-studio-tools-*`, which fixes the stale `mv anime-studio-tools-1.2` line.
## v1.3.1

- `check_skill_drift.py`: the file comparison now ignores install-pin version strings (`--branch vX.Y`, `refs/tags/vX.Y.tar.gz`, the `anime-studio-tools-X.Y` tarball folder, "Pin the `vX.Y` tag", "at tag `vX.Y`", "check out vX.Y"). A tag cannot contain docs that name itself. Such files get an INFO line. The bundle's pinned tag must still equal the checkout's tag, which is checked separately. New `--self-check` flag.

## v1.3

Merges the lessons that were only in local copies of the skills into the docs, and adds a drift checker. Synced from the Comic to Anime Studio bundle.

- New `tools/check_skill_drift.py`: checks that an install is on a release tag with no local edits, is not behind the latest release, matches the tag pinned in the bundle, equals what the bundle would sync, and that local pointer skills hold no script copies and reference `$ANIME_STUDIO`. One DRIFT line per problem; exit 1 on drift.
- `analyze_song.py --heard-as variant=word` (repeatable): extra fuzzy matches for re-detection when Whisper hears an odd word as something else. Complements `--alias`; both are opt-in.
- Docs:
  - `anime-studio-eleven-labs-usage`: new reference section with the full audio-tag catalogue and measured pauses, model billing, the very-short-SFX method (request 1.3×, trim at −40 dB), QA checks (near-silence, tonal combs, clipping, decoded peak after lossy encoding), loop seams, music parameters, credit-meter lag, voices API, dos and don'ts, open questions.
  - `anime-studio-generated-footage`: generation lessons (face-down phone glow wording, wet-glass bias, hand near an object, vehicles, multi-subject prompts, bone-plate skull check, cached-image re-read, whole-master QA sheet with `-fps_mode vfr`).
  - `anime-studio-light-flash-effects`: relative-threshold tracking formulas, silhouette fill, ≥30 px clearance for background lights, reference brightness numbers.
  - `anime-studio-song-analysis`: reference section on half-time felt bars, parentheses, re-detection scoring, failure modes and accuracy caveats.
  - `anime-studio-music-video-workflow`: explicit review-or-straight-through question with an optional idea-partner step, reuses (R), timed lights in post (`rectlight`), grade numbers, why the QA gate exists.
  - `anime-studio-timeline-assembly`: ≥0.4 YAVG residual before a cut to black, trim-without-fade note.
  - `anime-studio-ultra-slow-camera-moves`: measured pan-speed table and reference verification numbers.
  - Smaller additions to editing-craft, song-meaning-concept, phone-screen-composites, hyperframes-assembly, still-image-compositing and setup (update steps, drift check, off-box system packages).
- `.gitignore`: also ignore `hf/`, the `node22` symlink and the unpacked `node-v*/` folder that `install.sh --hf` creates.

## v1.2

Lessons from the 53-shot episode run (warp lip-sync fixes, word-level `transcribe_check`), references from cut-outs only, recipes for motion and effects, SFX/foley (`make_sfx.py`), viseme lip-sync, automatic lip-sync check (`sync_check.py`), object compositing, and the QA gate (`qa_gate.py`, `assemble_scene.py --qa/--qa-skip`).

## v1.1

Full skill docs in `docs/`; install retargeted at v1.1.

## v1.0

Initial public release.
