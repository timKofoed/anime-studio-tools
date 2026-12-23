# Recipe: an episode from one shotlist.json (run_episode.sh)

One project file, one command. Every scripted step reads `shotlist.json`, checks its own output and writes a JSON
report; `run_episode.sh` runs them in order, records progress, resumes after a stop, and halts only where a person
is needed. Reasoning goes to the frames and items the reports name, nothing else.

## 1. Write shotlist.json
Paths are relative to the file. Example: `$ANIME_STUDIO/examples/shotlist_example.json`.

| Key | What |
|---|---|
| `title`, `fps` (24), `size` ([1280, 720]), `fade_in`, `fade_out` | cut basics |
| `total_frames` | optional: the last shot is shortened or lengthened (within its clip) so the cut has this length |
| `style` | house style line; starts every generated prompt |
| `characters.<key>` | `name`, `look` (the verbatim character block), `sheet` (model sheet), `cutout` (RGBA crop), `voice` (the voice the user picked), `model` |
| `settings.<key>` | `look`, `sheet`, `ambience` (a key of `ambience`), `first_frame` (true when the sheet is the clip's first frame: aspect is checked) |
| `ambience.<key>` | a WAV (looped) or `{"kind": "night"}` / `{"kind": "fire"}` (`make_ambient.py`) |
| `lines.<id>` | `speaker` (character key), `text` (may hold ElevenLabs `[tags]`; checks use the text without them), `wav` |
| `sfx` | `cues` (the `make_sfx.py` cue sheet; cues may be anchored with `shot` + `frame`), `duck_db` (SFX dip under dialogue, e.g. 6) |
| `mix` | `voice_gain_db`, `ambient_volume`, `limit`, `master_gain_db`, `cut_fade_ms` (fade every join), `declick` ranges |
| `qa` | passed to the gate (`black_ok`, `hold_ok`, `waive`, `thresholds`, see `qa-gate.md`) |
| `shots[]` | `id`, `kind` (`dialogue` = speaker on screen, lip-synced; `vo` = voice over the picture at `voice_offset`, default 0.5 s; `action`), `clip`, `line`, `characters`, `setting`, `action`, `camera`, `duration` (seconds asked of the video model), `frames` (length in the cut), `in` (first frame used; two entries may share one clip), `hold` |

`shotlist.py validate shotlist.json` checks the schema, keys and files (exit 1 on errors). `shotlist.py prompts`
writes `work/prompts.md/.json`: per shot, the prompt (style line + character blocks + setting + action + camera,
characters cited as `<IMAGE_n>`), `reference_image_paths`, duration and aspect. Generate the clips from it
(GenerateVideo is a tool call, not a script) and save each one at its `clip` path as soon as it returns.

## 2. Run it
```bash
PYTHON=$ANIME_STUDIO/envs/core/bin/python ANIME_FACE_CASCADE=$ANIME_STUDIO/models/lbpcascade_animeface.xml \
  bash $T/run_episode.sh /workspace/<project> --name ep1
bash $T/run_episode.sh /workspace/<project> --list               # the steps
bash $T/run_episode.sh /workspace/<project> --from lipsync        # redo from a step (clears later stamps)
bash $T/run_episode.sh /workspace/<project> --only cut            # one step
```

| Step | Tool | Output | Stops the run when |
|---|---|---|---|
| validate | `shotlist.py validate` | `work/validate.json` | schema or file errors |
| refs | `check_refs.py` | `work/check_refs.json` | a sheet or cut-out is missing, has no alpha, or its colours do not match (fail); halo / aspect are review |
| prompts | `shotlist.py prompts` | `work/prompts.md` | never |
| clips | (built in) | list of missing clips | clips are missing (exit 3: generate them) |
| shots | `check_shots.py` | `work/check_shots.json` | a clip is too short or a dialogue clip has no speech (fail); drift / no face are review |
| tts | `tts_batch.py` | `lines/*.wav`, `takes/tts_batch.json` | a line has no take that passes the word check (uses ElevenLabs credits; `--dry-run` counts characters) |
| lipsync | `auto_lipsync.py` | `ls/<id>.mp4`, `ls/<id>_plan.json` | a shot fails every candidate |
| scene0, rough | `build_scene.py --no-sfx`, `assemble_scene.py` | `scene_nosfx.json`, `renders/<name>_nosfx.mp4` | a voice does not fit its shot, a clip is too short |
| spot | `spot_sfx.py propose` | `<cues>_proposed.json`, strips | there is no cue sheet yet (exit 3: write the prompts, save as the cue sheet) |
| sfx | `make_sfx.py gen` + `stem --scene --duck-db` | `work/sfx_stem.wav` | a cue has no take |
| scene, cut | `build_scene.py`, `assemble_scene.py --qa` | `scene.json`, `renders/<name>.mp4`, `renders/<name>_qa.json` | a render error (a gate fail goes on to autofix) |
| autofix | `qa_autofix.py --assemble` | `scene_fixed.json`, `renders/<name>_fixed.mp4` | never (open items go to the note) |
| note | `delivery_note.py` | `renders/<name>_delivery.md/.json` | never |

Progress: `work/progress.json` (status, exit code, seconds per step) and `work/<step>.log`; done steps are stamped
in `work/stamps/`. Exit 0 = done and the gate passed, 2 = done with review items, 1 = a step failed, 3 = stopped
for a person.

## 3. What is left for a person
- The page reading, shot list, character blocks and voice casting (written once into `shotlist.json`).
- Generating the clips from `work/prompts.md`; regenerating clips `check_shots` flags.
- Viseme plates: `check_plates.py` names the ones to regenerate (`lipsync-visemes.md`).
- SFX prompts for the proposed cues, and sounds with no picture event.
- The items in the delivery note's "Open items" (each with frames and a time code); typically a line under 1 s that
  `sync_check` cannot measure.

## 4. Measured on a 15 s, 4-shot section (2 dialogue shots, 12 SFX cues, existing clips and lines)
Starting from `shotlist.json` and the cue sheet, one `run_episode.sh` call ran all 15 steps in about 3 minutes on CPU
(lip-sync 139 s, gate 25 s): no hand-tuned offsets, no images looked at. Gate: REVIEW only for the one line under 1 s
(the same item the hand-tuned version has), transcript 2/2 (the short line is now heard on the wide retry), true peak
−1.0 dBTP with SFX ducked 6 dB (before: −0.6 dBTP when a voice peak met a hit). `spot_sfx.py` proposals against the
12 hand cues: 6 within ±2 frames (precision 0.30, recall 0.50).

## Limits
- `check_shots.py` drift checks are heuristics (torso skin share under the largest face, palette, sheet distance); they
  flag outliers with frame ranges, they do not judge the drawing. Shots may also declare optional `"locomotion"` (`"run"`, `"walk"`, `"fly"`, `"zero_g"`, or `{"mode", "bbox", "ground_y"}`) and `"gaze"` (`"mutual"`, `"camera"`, or `{"mode", "target", "eyes"}`); `check_shots.py` and `qa_gate.py` run `check_locomotion.py` / `check_gaze.py` automatically and emit diagnostic contact sheets.
- `spot_sfx.py` sees motion, not meaning: off-screen and "story" sounds are missed, and a moving camera on a static
  scene can still produce a proposal.
- `auto_lipsync.py` cannot measure lines under about 1 s of speech; they stay `review` and use the phrase-anchored offset.
- `qa_autofix.py` re-assembles once; it never loops and never changes creative choices.
