# Recipe: the QA gate (one script, only the flagged frames get reasoning)

Read this before delivering any section or cut, and when `qa_gate.py` reports something. The rule: scripts make each step right, `qa_gate.py` checks the result, and you look only at the frames it lists. Do not step through a cut by eye.

## Run it
```bash
# a section or the final cut, right after assembling (--qa runs the gate on the new file)
$PY $T/assemble_scene.py --config scene.json --output renders/final.mp4 --qa
# or on any existing render
$PY $T/qa_gate.py --config scene.json --video renders/final.mp4 --out work/qa/final
# before there is a video: per-shot checks only (sync, viseme, composite)
$PY $T/qa_gate.py --config scene.json --out work/qa/shots
```
Useful flags: `--skip transcript,sync` (quick pass), `--only sfx,loudness`, `--reuse` (reuse sync, viseme and composite results newer than the video), `--set frozen_review=24` (one threshold). `--qa-skip` does the same on `assemble_scene.py`.
Exit code: 0 pass, 1 fail, 2 review only. Last stdout line: `QA_GATE REVIEW: 8 range(s) to look at -> work/qa/final.json`.

## Output
`<out>.json`: `overall`, `checks.<name>` (`status`, `summary`, `items`, `metrics`, `thresholds`), `waived`, and one flat list:
```json
"look_at": [{"start_frame": 3088, "end_frame": 3106, "time_s": 128.667, "check": "frozen", "shot": "S24",
             "severity": "review", "reason": "picture frozen for 19 frames (0.79 s)"}]
```
`<out>.md` is the same as a short table plus the list. Frames are 0-based frames of the checked video. Open only those ranges (`sheet_frames.py`, or `ffmpeg -i v.mp4 -vf "select=between(n\,A\,B),tile=3x3" -frames:v 1 x.png`), decide, fix the step that made them, and re-run with `--reuse`. A `fail` blocks delivery; a `review` is either fixed or named in the delivery note.

## Checks and default thresholds
| Check | What it measures | review / fail |
|---|---|---|
| `length` | frame count, fps, size vs scene.json; audio vs video length | A/V gap over 0.05 s / over 0.10 s; any count, fps or size mismatch fails |
| `black` | black frames (mean luma ≤ 20, p99 ≤ 40) outside the fades and `black_ok`; last frame black when `fade_out` is set | none / any |
| `frozen` | runs of identical frames (mean change < 0.02) | ≥ 18 frames (0.75 s) / ≥ 48 frames (2 s); shots with `"hold": true` skipped |
| `duplicates` | a cut whose first frame equals the previous shot's last; 3 or more repeated frames inside an un-warped, smoothly moving shot | repeats / the cut case |
| `picture_pops` | jumps that are not at a shot boundary; one-frame flashes or stale frames (frame differs from both neighbours, which match) | a jump or stepped motion (jumps every k frames) / a one-frame pop |
| `audio_pops` | single-sample clicks (second difference over the local RMS ≥ 10, step ≥ 0.25 anywhere; ≥ 8 and ≥ 0.05 at a cut); level jump over a cut with no dialogue (≥ 12 dB, above −35 dB) | clicks elsewhere, level jumps / a click at a cut |
| `loudness` | integrated LUFS, true peak, full-scale samples | outside −18…−12 LUFS or above −1.0 dBTP / outside −24…−9, above −0.3 dBTP or clipped samples |
| `silent_gaps` | mix silent (below −70 dB) for 0.4 s or more; each placed voice WAV is in the mix (not more than 9 dB below it) | silent gap / silent gap under a line, or a line missing from the mix |
| `sfx` | every cue of `sfx.cues`: energy onset (or peak, for `"sync": "peak"`) within ±0.10 s of its time, not clipped (≥ −0.3 dBFS), peak not under −30 dBFS, nothing audible, and present in the final mix | none / any |
| `sfx_picture` | every `hard` cue (contact sound) has a picture motion event (`spot_sfx.py` onset, peak, impact, cut or flash) within ±3 frames (`sfx_pic_tol`); `"picture": false` on a cue skips it (off-screen sound) | no event / – |
| `transcript` | `transcribe_check` on the dialogue stem rebuilt from scene.json (voice WAVs at their offsets), never on the mix: Whisper hallucinates on SFX. A missed line is asked again on its own stretch; a short line (≤ 2 words or < 1.2 s) once more on its stretch ±0.6 s with 0.5 s of silence in front (`wide_retry` in the metrics) | coverage 0.5–0.7 / below 0.5 |
| `sync` | `sync_check.py scene` (its `failures.json`) | its `review` / its `fail` |
| `viseme` | `viseme_lipsync.py check` for every shot with `"viseme"` | none / failing frames |
| `composite` | `check_path_motion.py` and `check_composite.py` for every shot with `"composite"` | none / failing frames |

## scene.json keys it reads
```json
{ "sfx": {"path": "work/sfx_stem.wav", "cues": "sfx/cues.json"},
  "shots": [
    {"id": "S02", "src": "shots_vis/S02.mp4", "frames": 247, "voice": {"wav": "lines/L01.wav", "offset": 0.65},
     "viseme": {"clip": "shots/S02.mp4", "frame": 5, "box": "370,70,320,320", "plates": "plates", "debug": "shots_vis/S02_vis.json"}},
    {"id": "S50", "src": "shots/S50_comp.mp4", "frames": 96,
     "composite": {"spec": "arrow/path.json", "base": "shots/S50.mp4", "clean": "arrow/clean.mp4", "layer": "arrow/layer", "offset": 0}},
    {"id": "T1", "src": "shots/title.mp4", "frames": 72, "hold": true} ],
  "qa": {"black_ok": [[0, 12]], "hold_ok": [[300, 340]], "flash_ok": [[500, 502]], "audio_ok": [[900, 910]],
         "thresholds": {"frozen_review": 24},
         "waive": [{"check": "sync", "shot": "S08", "note": "checked by eye, short line"}]} }
```
`sfx.cues` is the cue sheet of `make_sfx.py` (the gate fails if it is set without `sfx.path`). `viseme.comp` and `composite.comp` default to the shot's `src`; checker frames map to the cut as shot start + clip frame − the shot's `in`. Shots marked `"flash": true` skip the pop checks (light flashes). A waiver needs a `shot` or `frames` and a note; waived items move to `waived` in the JSON and no longer count.

## Auto-fixes (qa_autofix.py)
`$PY $T/qa_autofix.py --scene scene.json --qa renders/cut_qa.json --out scene_fixed.json --assemble renders/cut_fixed.mp4`
applies only fixes the report pins down exactly, re-assembles once and re-runs the gate:

| Flag | Fix |
|---|---|
| `audio_pops` click at a cut | `"cut_fade_ms": 8` (8 ms fades on every shot's clip audio and every voice WAV) |
| `audio_pops` click elsewhere | `"declick": [[t0, t1]]` (ffmpeg `adeclick` only in that range) |
| `frozen` at the end of a shot | the shot ends 2 frames into the freeze, if its voice still fits (+0.10 s) |
| `loudness` true peak | SFX stem re-made ducked 6 dB under dialogue (or SFX / master gain lowered by the excess) |
| `sync` review/fail with a measured offset ≤ 0.25 s | `voice.offset += offset_s` (not for "line too short to measure") |

Everything else is listed in `scene_fixed.json.autofix.json` under `left_for_review` with the reason it was not fixed.
`delivery_note.py` then writes the delivery note from the (fixed) report.

## How to act on a flag
- `sync`, `viseme`, `composite`: follow the recipes `sync-check.md`, `lipsync-visemes.md`, `object-compositing.md`; their JSON files sit next to the gate's output.
- `sfx`: re-time or re-generate that cue (`sfx-foley.md`), re-make the stem, re-assemble.
- `picture_pops` stepped motion or a jump inside a source clip: regenerate the clip or cover it with a cut; a splice inside a warp: re-warp that shot.
- `frozen` at the end of a warped shot: the source ran out; use a longer take or shorten the shot.
- `audio_pops` at a cut: `qa_autofix.py` (or `"cut_fade_ms": 8` in scene.json); elsewhere: look at the cue or the bed there, or a `"declick"` range.
- `sfx_picture`: step through ±6 frames of the cue (`sheet_frames.py`) and move the cue to the contact frame, or mark it `"picture": false`.
- `transcript`: the line is not audible in the dialogue stem (wrong WAV, offset or take); fix the voice, not the mix.
- `locomotion`: inspect `*_locomotion_sheet.png` next to the gate output. For `run`/`walk`, regenerate shots where feet run over empty air (`AIR_RUNNING`) or slide against ground flow (`FOOT_SLIDE`). For `fly`/`zero_g`, regenerate with explicit tucked/floating-legs wording when `AIR_RUNNING_IN_FLIGHT` flags pumping legs. Optional per-shot `"locomotion": "run"|"walk"|"fly"|"zero_g"` or `{"mode": "run", "bbox": [x,y,w,h], "ground_y": 0.85}` in `shotlist.json` / `scene.json`.
- `gaze`: inspect `*_gaze_sheet.png` next to the gate output — it composites a temporary guideline from each eye base through the pupil across the target's eye-band, hair, and chin zones. Regenerate close-ups flagged `LOOKING_AT_CHIN`, `LOOKING_AT_HAIR`, or `GAZE_MISS`. Optional per-shot `"gaze": "mutual"|"camera"` or `{"mode": "target", "target": [x, y], "eyes": "override.json"}` in `shotlist.json` / `scene.json`.

## Limits
- Picture checks work on a 320-pixel gray copy: they find jumps, freezes and black frames, not small drawing errors.
- The click detector sees single-sample discontinuities; a crackle or fire bed with sharp transients can still show up as a `review`.
- Two overlapping SFX cues are judged inside their own windows (from the end of the previous cue to the start of the next).
- `sync` needs `models/lbpcascade_animeface.xml` (`setup_envs.sh`). Without it the gate reports a `review` for that, because the sync verdicts are then unreliable.
- A passing gate means the measured things are right. It does not judge story, framing or style.
