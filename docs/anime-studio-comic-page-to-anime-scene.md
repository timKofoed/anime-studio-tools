# Comic page to anime scene

Turn a finished page into a short scene that looks like an ordinary anime episode, not a moving comic strip. You read the panels, cut the characters out, rebuild the setting, restyle the characters as anime model sheets, plan the shots in normal TV framing, generate each shot, give every line a chosen voice with lip-sync, then assemble and check.

Related skills: **anime-studio-animate-still-parts** (cut-outs, clean plates, an animated panel as an opener), **anime-studio-grok-imagine-usage** (GenerateImage/GenerateVideo parameters and limits), **anime-studio-eleven-labs-usage** (voices, tags, credits), **anime-studio-shot-qa** (contact sheets, frame and cut checks), **anime-studio-timeline-assembly** and **anime-studio-hyperframes-assembly** (bigger edits).

## Worked example (neutral, invented)
"Rooftop garden": a two-panel page. Top panel: **Mara**, a woman in her thirties in a green raincoat, waters tomato plants on a city rooftop at dusk. Bottom panel: **Ilan**, a man in his thirties in a grey courier jacket, leans on a red bicycle by the rooftop door. Lines: Mara, "They finally bloomed." Ilan, "Told you they would." The example configs below are from the test run of this skill: 3 shots, 263 frames (10.96 s), 1280x720, 24 fps.

## Automated path (shotlist.json + run_episode.sh)
Write one `shotlist.json` (characters, settings, lines, shots; schema and fields: `docs/recipes/automation.md`, example `$ANIME_STUDIO/examples/shotlist_example.json`), then run every scripted step with progress and resume:
```bash
PYTHON=$PY bash $T/run_episode.sh /workspace/<project> --name ep1     # --from STEP, --only STEP, --list, --dry-run
```
Steps: `shotlist.py validate` → `check_refs.py` → `shotlist.py prompts` (GenerateVideo prompts + reference paths per shot) → clips present → `check_shots.py` → `tts_batch.py` → `auto_lipsync.py` → `build_scene.py` → rough cut → `spot_sfx.py` (only when there is no cue sheet yet) → `make_sfx.py gen` + `stem --duck-db` → `assemble_scene.py --qa` → `qa_autofix.py` → `delivery_note.py`. It stops (exit 3) only where a person is needed: clips to generate, SFX prompts to write. Read the step's `work/<step>.log` and the frames it names; the sections below explain what each step does and how to do it by hand.

## Workflow

### a. Read the page
Look at every panel yourself and write down:
- Who is in the scene, with a short fixed description: hair, face, build, every garment with colour, props, marks.
- The setting: place, time of day, weather, key props.
- Dialogue in page order, attributed to a speaker, copied exactly.
- The action that goes with each line.

Split a page into panels along its gutters (check the boxes it prints by eye; crop by hand if the gutters are not clean):
```bash
$ANIME_STUDIO/envs/core/bin/python $ANIME_STUDIO/tools/split_panels.py page/page.jpg --outdir work/panels
```

Pages may not be in reading order (file numbers can start anywhere). Check the story order from the action (what is cut, dropped or handed over) before planning shots, and note the order you chose.

### b. Cut out the characters and make a clean plate
Use the animate-still-parts tools. Prefer **BiRefNet** (`birefnet-general`); `isnet-anime` failed on inked art.
```bash
PY=$ANIME_STUDIO/envs/core/bin/python; T=$ANIME_STUDIO/tools
$PY $T/cutout.py work/panels/panel1.png --mask work/mask_a.png --cutout work/cut_a.png --model birefnet-general --keep 80,60,420,510
$PY $T/clean_plate.py work/panels/panel1.png work/mask_a.png --output work/plate.png --dilate 25 \
    --model $ANIME_STUDIO/models/big-lama.pt --add-box 690,90,990,185      # --add-box also fills a speech bubble
```
Cut one character per file, plus any prop that must stay consistent. Put each cut-out on a plain grey background as a reference still. Check that no speech bubble or lettering is left on the plate (`--add-box` paints it out).

### c. Anime model sheets from the cut-outs
Do not use the inked cut-outs as the only character reference: heavy comic rendering pulls the shots back to a comic look. Generate a **clean 2D cel-shaded anime** model sheet per character (full body, neutral pose, plain grey background) and an anime background of the setting with nobody in it. Pass the cut-out and plate as `reference_image_paths`, and paste the same fixed character block every time.

Inspect each sheet: any feature that appears here (an extra accessory, a changed hairline) will appear in every shot. Keep the cut-outs as a design check. Before making shots, run the reference preflight (anime-studio-grok-imagine-usage: References): one test image per cut-out, checked by eye.

### d. Plan a TV-framed shot list
Write 3–8 shots as an ordinary episode scene: an establishing wide, action coverage, close-ups for details, reaction shots. Use normal camera language (push-in, MCU, CU). Never copy panel borders, gutters, captions or speech bubbles, and never ask for on-screen text. Give each spoken line its own shot, preferably MCU or CU so the mouth reads. Put the line and the speaker into the scene config.

Optional opener: an animated version of the original panel (animate-still-parts), as in the example's `s0`.

### e. Generate each shot
GenerateVideo with `reference_image_paths` = the model sheets + the setting, cited as `<IMAGE_0>`, `<IMAGE_1>` … (if `image_path` is also set it becomes `<IMAGE_0>` and the references start at `<IMAGE_1>`). For every prompt:
- Paste the **same** style prefix and the **same** character block (never paraphrase).
- Describe motion, camera, lighting and who is in frame. Say "only these two people" or "only this one person".
- For dialogue shots, ask the character to say the exact line with a voice direction and "lips move with the words". The generated voice is replaced later, but the generated mouth timing is what you warp.
- Repeat the negatives: no comic panels, no panel borders, no speech bubbles, no text, no subtitles.
- With references use `16:9` and `720p` (1080p is not available with references). 4–9 s per shot. Batches of 8–12 calls; independent shots in parallel.
- Fast or physical action (projectile, strike, fall, impact, magic): split and prompt it per `docs/recipes/motion-and-effects.md`.

Prompt templates:
```text
STYLE: Clean 2D anime TV series style, crisp clean line art, cel shading, painted background, no heavy comic ink hatching.
SHEET (GenerateImage, cut-out as <IMAGE_0>): Anime TV series character model sheet, clean 2D cel-shaded anime style, full-body front view of the same character as <IMAGE_0>, relaxed neutral pose, plain flat grey background. Character: {CHARACTER_BLOCK}. Single character only, no text, no labels, no speech bubbles, no panel borders.
SETTING (GenerateImage, plate as <IMAGE_0>): Anime TV series background art, wide 16:9 view of the same place as <IMAGE_0>: {SETTING}. Empty scene, no people, no animals, no text, no panel borders.
SHOT (GenerateVideo): {STYLE} {LIGHTING}. {FRAMING AND CAMERA} of {SUBJECT citing <IMAGE_n>} in {SETTING citing its ref}. {ACTION}. {DIALOGUE: She says softly: "They finally bloomed." Her lips move with the words.} Only this one person. No comic panels, no panel borders, no speech bubbles, no text, no subtitles.
```
Example character block: `a woman in her mid-thirties with shoulder-length dark brown hair, warm brown eyes, a green hooded raincoat over a cream sweater, dark jeans, yellow rubber boots, holding a metal watering can`.

If GenerateVideo is not available, stop after the sheets and the shot list and say so.

### f. Check the takes
Contact sheet per clip (anime-studio-shot-qa), and look at it. Reject panel borders, bubbles, text, a drifted costume or face, extra people or animals, or broken staging. Regenerate once or twice, then accept and note the flaw. GenerateVideo output in the test was 1280x720, 24 fps, 121 frames for 5 s, with an extra cover-image video stream: always map `0:v:0` (the tools here do).

### g. Re-voice the lines (ElevenLabs)
Review ElevenLabs' terms yourself before using its audio (https://elevenlabs.io/terms-of-use). The key is only from env `ELEVENLABS_API_KEY`; never print, log or commit it. If it is missing, ask the user to add it as a bot secret (never paste it into chat), or keep the generated voices / use captions.

The generated voices drift between shots, so each line gets a voice the user chose (anime-studio-eleven-labs-usage: list the voices, let the user pick one per character, never assume a default). Then:
1. **Takes.** 2–3 takes per line with eleven_v4 and an audio tag for delivery, e.g. `[softly, relieved] They finally bloomed.` Avoid `...` unless the pause is wanted: an ellipsis made one take too long for the mouth (warp rate 0.59, visible slow motion); the take without it gave 0.70.
2. **QA.** `line_qa.py takes/*.mp3` prints length, speech span, peak, silence share, longest pause and what Whisper hears. Drop takes that mishear the words.
3. **Prepare.** `prep_line.py takes/l1_b.mp3 lines/line1.wav` trims to the speech (+ pads) and loudness-normalises to −18 LUFS, true peak −1.5 dB, 48 kHz.
4. **Phrase spans.** `phrase_spans.py shots/s1.mp4 lines/line1.wav --json work/spans.json` prints Whisper words, phrases and **energy spans**. Use the **snapped** spans (Whisper phrases trimmed to loudness; energy spans when no words were heard) for **both** clip and line, and pass every phrase pair: Whisper starts in generated clips ran 0.35–0.45 s early, and mixing kinds or collapsing to one first-to-last span put the voice up to 0.5 s ahead of the mouth.
5. **Pick the take whose phrase length is closest to the clip's own spoken span**, then warp:
```bash
$PY $T/warp_lipsync.py --clip shots/s1.mp4 --clip-spans "1.92-3.16" --line-spans "0.04-1.80" \
    --out work/s1_warp.mp4 --plan work/s1_plan.json            # add --tail 1.5 to keep more of a reaction after the line
```
It retimes the clip piecewise so the mouth moves while the new line speaks, and the plan gives `frames` (use as the shot length) and `audio_offset` (where the WAV starts in the shot). **`--method nearest` is the default and the only one to trust for faces:** every output frame is an original generated frame (slowed parts hold frames, like limited animation), so a mouth never ghosts or smears. Do **not** use motion interpolation (`--method mci`, ffmpeg `minterpolate`) on mouths: in the test it tore and smeared the thin mouth line wherever the mouth opened or closed (visible at about 6 s, rate 0.7). `--method blend` cross-fades neighbouring frames and leaves a faint double mouth line; use it only for non-face shots. Keep rates between about 0.7 and 1.4 (a warning prints outside 0.6–1.6): slower than that shows as obvious holds, so pick a take closer in length or regenerate the shot with timing closer to the line. About 5 s per clip on CPU.
   For visible mouths in medium and close shots, give each sound its own mouth shape (aiueo, n and closed) with `$ANIME_STUDIO/docs/recipes/lipsync-visemes.md`; read it only when needed.
   If the line's speech starts later than the clip's, the tool keeps the WAV at offset 0 and slows the clip's lead-in (it prints the rate) instead of failing. `--tail` is capped at the source left after the last phrase (a note is printed); otherwise the tail would be squeezed into a few frames and play far too fast. Give action shots a long `--tail`, but only where the source has room.
   Whisper can drop the very first word of a line cut tight to its start; if a prepared line seems to lack a word, check a copy with 0.4 s of silence in front before concluding the take is bad.
6. `mouth_motion.py work/s1_warp.mp4 --box x0,y0,x1,y1` cross-checks when the mouth moves.
7. **Sync check, automatic:** run `sync_check.py` on every warped shot (section) and again on the finished cut (`assemble_scene.py --sync-check`); fix any `fail`/`review` before delivery. Spans, thresholds and fixes: `$ANIME_STUDIO/docs/recipes/sync-check.md`.

### h. Ambience and assembly
```bash
$PY $T/make_ambient.py --kind night --duration 12 --output work/bed.wav --seed 7     # or an ElevenLabs SFX bed
$PY $T/assemble_scene.py --config scene.json --dry-run
$PY $T/assemble_scene.py --config scene.json --output final/scene.mp4 --report work/report.json
```
A shot with `voice` drops its own clip audio and plays the WAV `offset` s after the shot starts. With `"duck": true` the bed is sidechain-compressed under the dialogue (threshold 0.02, ratio 4, attack 40 ms, release 500 ms). `fit` per shot: `cover` (default, fill and centre-crop), `pad` or `stretch`, so a panel with another aspect ratio is not distorted. Fades in and out; the last frame is fully black. The test mix came out at −14.9 LUFS, peak −2.4 dB.
Sound effects (spotting, layering, levels, providers, `make_sfx.py` and the `sfx` stem key): read `docs/recipes/sfx-foley.md`.

**QA gate:** assemble every section and the final cut with `assemble_scene.py ... --qa` (runs `qa_gate.py`: sync, mouth alignment, composites, black/frozen/duplicate frames, pops, loudness, SFX cues, dialogue stem; `--qa` replaces `--sync-check`). Read only the frames in its `look_at` list: `docs/recipes/qa-gate.md`. Add `"sfx": {"cues": ...}` and per-shot `"viseme"`/`"composite"` entries to scene.json so it can check them.

### Longer episodes (many pages)
- Prefer `run_episode.sh` (it resumes from `work/stamps/`; progress in `work/progress.json`).
- Write a shot map (`S01:<generated file>`) to disk the moment each clip returns, and copy the clip into `shots/` right away. Generated files are only in a store until you do.
- Run lip-sync, TTS batches and assembly with `nohup … > log &`, keep commands short, and keep a progress note that a restart can resume from.
- A line spoken over action (no visible mouth) is a voice-only shot: `voice` with an `offset`, no warp. One long shot carrying two lines can be two entries with the same `src` and different `in`/`frames`.

### i. Speech-to-text check and delivery
```bash
$PY $T/transcribe_check.py final/scene.mp4 --config scene.json
```
Every expected line must be a HIT in its shot (words are matched to a shot by their own timestamps; if a line right next to a cut still misses, transcribe that stretch of the final audio on its own before changing anything). Then run frame_check and cut_detect (anime-studio-shot-qa). Deliver the video with a short note: shots, voices used, measured length, honest caveats (voice consistency, mouth visibility, any slow-motion in a warp). Keep a sidecar `.srt`; burn captions in only if asked.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/split_panels.py`
- `$ANIME_STUDIO/tools/assemble_scene.py`
- `$ANIME_STUDIO/tools/make_ambient.py`
- `$ANIME_STUDIO/tools/make_sfx.py`
- `$ANIME_STUDIO/tools/sync_check.py`
- `$ANIME_STUDIO/tools/transcribe_check.py`
- `$ANIME_STUDIO/tools/audiolib.py`
- `$ANIME_STUDIO/tools/line_qa.py`
- `$ANIME_STUDIO/tools/prep_line.py`
- `$ANIME_STUDIO/tools/phrase_spans.py`
- `$ANIME_STUDIO/tools/warp_lipsync.py`
- `$ANIME_STUDIO/tools/viseme_lipsync.py`, `$ANIME_STUDIO/tools/get_rhubarb.sh` (recipe lipsync-visemes)
- `$ANIME_STUDIO/tools/mouth_motion.py`
- `$ANIME_STUDIO/tools/run_episode.sh` (whole pipeline from shotlist.json, progress + resume; recipe automation)
- `$ANIME_STUDIO/tools/shotlist.py` (validate the shotlist, fill video prompts, list lines)
- `$ANIME_STUDIO/tools/check_refs.py` (reference sheets and cut-outs: alpha, halo, palette match)
- `$ANIME_STUDIO/tools/tts_batch.py` (missing lines: ElevenLabs takes, prep, word check)
- `$ANIME_STUDIO/tools/auto_lipsync.py` (span candidates, warp, sync check, offset nudge; no hand tuning)
- `$ANIME_STUDIO/tools/build_scene.py` (shotlist + lip-sync results -> scene.json and ambience bed)
- `$ANIME_STUDIO/tools/spot_sfx.py` (SFX cue proposals from picture motion, anchored to shot + frame; compare with a sheet)
- `$ANIME_STUDIO/tools/check_plates.py` (viseme plates: lists the ones to regenerate; recipe lipsync-visemes)
Examples:
- `$ANIME_STUDIO/examples/rooftop-scene.json`
- `$ANIME_STUDIO/examples/sfx-cues.json`
- `$ANIME_STUDIO/examples/shotlist_example.json`
