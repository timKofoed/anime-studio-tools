# Recipe: sound effects and foley for a scene

Read this when a scene's dialogue and ambience are in and it is time to add the sounds of things happening.
Tools: `tools/make_sfx.py` (cue sheet → takes → SFX stem) and the `sfx` key in `tools/assemble_scene.py`.

## 1. What a scene's soundtrack is made of
Dialogue, ambience (the place), spot or "hard" effects (things that hit, break, cut), foley (bodies and props: cloth,
footsteps, handling), design elements (stylised sounds for magic, a waking tree, a blade glint) and music.
Every layer has one job; dialogue carries the story and the rest sits around it.

TV anime is mostly cut from sound libraries and layered by a small team under the sound director (onkyo kantoku),
not recorded on a foley stage, so a "library plus layering" workflow with generated sounds fits the style.
Anime also uses stylised sweeteners realism would not: a bright *shing* when a blade catches the light, exaggerated
whooshes on fast motion, a short silence before a big hit.

## 2. Spot the scene (make the cue sheet)
Watch the cut frame by frame (contact sheets at 8–24 fps around each event, `qa_sheet.sh` or ffmpeg `tile`) and write
one cue per event: time, what happens, the sound, layer. Ask for every shot:
- Does something **touch, hit, break, cut, land or fall**? A hard effect on the contact frame.
- Does a **character move a prop or their clothes**? Foley (draw, grab, cloak, steps).
- Does something **start moving fast or appear**? A whoosh on the start of the motion, not on the end.
- Is something **alive, magic or story-important**? A design element (groan, shimmer, drone) that rises with it.
- What stays **in the air afterwards**? Settling sounds: pages fluttering, a knife's last clatter, drips.
Skip what is off-screen or too small to matter; a clean scene with 10–16 cues in 20 s beats a busy one.

**Start from proposals:** `$PY $T/spot_sfx.py propose --scene scene.json --video renders/rough.mp4 --out sfx/cues_proposed.json --sheets work/spot`
reads the picture (camera-compensated motion on a 4×3 grid, held frames filled) and proposes cues on motion onsets
(foley), motion peaks, impacts (motion that stops dead: `hard`, `"sync": "peak"`), cuts and flashes, each anchored
to `shot` + `frame` with a 6-frame strip in `--sheets`. Keep, move or delete them and write each `prompt`; sounds with
no picture event (a groan, an off-screen drip) you add by hand. `spot_sfx.py compare --proposed … --cues … --scene …`
scores proposals against a finished sheet (precision/recall at ±2 and ±6 frames). On a 15 s test it found half of
twelve hand cues within ±2 frames; treat it as a first pass, not a cue sheet.

**Anchor cues to the picture:** a cue may give `"shot": "S07", "frame": 97` instead of `"t"`; `make_sfx.py stem` and
`qa_gate.py` place it through the scene's shot table (`--scene scene.json`), so it stays on its frame when shots
before it change length.

## 3. Sync
- Put the transient of an impact on the frame where contact happens (`"sync": "peak"`); at 24 fps one frame is 42 ms
  and 2 frames off is already visible. Sounds with a slow attack (whooshes, groans) are placed by feel, starting with
  the motion (`"sync": "onset"`, with `fade_in`).
- A cut that changes the location changes the ambience on the cut. A sound can start a few frames before a cut to pull
  the viewer into the next shot.
- Keep hits out of words: move an effect into a gap in the line if the picture allows, otherwise make it quieter.

## 4. Layer
Build big moments from 2–3 parts with different jobs, each its own cue: a body (thud, crack), a texture (wet squelch,
leaves, sap) and a tail or design layer (groan, shimmer). More than that turns to mush. Overlap them by a few frames.
Example from the test: branch cut = crack (hard, on the contact frame) + sap ooze (foley, from the next frame) + tree
groan (design, fading in half a second later).

## 5. Levels
`make_sfx.py` levels every take to its layer (RMS over the audible part) and caps peaks; tune with `gain_db`:
| layer | base | relative to dialogue (about −12 dB RMS at its loudest in a 400 ms window) |
|---|---|---|
| hard | −16 dBFS | 5–8 dB under; may briefly match it in a gap without words |
| design | −21 | 8–12 dB under, rising and falling with the moment |
| foley | −22 | 10–12 dB under; quieter (−5 to −9) for sparse drips or cloth under a line |
| bg | −30 | 15–20 dB under the dialogue, ducked further while someone speaks |
The final limiter in `assemble_scene.py` catches transient peaks. Check by measuring, then by listening on headphones
and small speakers. Delivery targets differ (about −23 LUFS broadcast, −16 to −14 LUFS online).

## 6. Generate and QA
Prompt = concrete source + action + material + space + one audio word (impact, whoosh, one-shot, loop, ambience),
e.g. `heavy hardcover book falling flat onto the ground, loud dull thump with a leathery slap, close-up foley impact, one-shot`.
Ask for about 1.3× the needed length; `make_sfx.py` trims the lead-in, cuts to `dur` and fades. QA flags near-silent,
quiet (peak under −30 dBFS, often noise) and clipped takes and makes one more take. Sparse sounds such as drips are
mostly silence by design and pass. Keep earlier takes by bumping `"take"` on the cue.

## 7. Run it
```bash
$PY $T/make_sfx.py gen   --cues sfx/cues.json                       # provider from the file or --provider
$PY $T/make_sfx.py stem  --cues sfx/cues.json --out work/sfx_stem.wav --scene scene.json --duck-db 6   # anchors + ducking
$PY $T/make_sfx.py sheet --cues sfx/cues.json --out sfx/cue_sheet.md
```
`--duck-db 6` (or `"duck_db": 6` in the cue sheet) lowers the stem by 6 dB while a voice line plays (30 ms attack,
200 ms release), so a hit under a word no longer pushes the true peak over −1 dBTP. Then add
`"sfx": {"path": "work/sfx_stem.wav", "gain_db": 0}` to the scene config and assemble. Cue times are on the
scene timeline (`"start"` lets them be episode times for an excerpt).

## 8. Providers (swappable)
| provider | what | licence / cost | status |
|---|---|---|---|
| `elevenlabs` (default) | ElevenLabs sound effects API | paid plan for commercial use; credits per second (see anime-studio-eleven-labs-usage) | tested |
| `moss` | MOSS-SoundEffect v2.0, local open model, 48 kHz, up to 30 s | Apache-2.0 weights and code (model card, checked 2026-12-10) | not tested here: needs a GPU (CUDA per the card; Apple Silicon `mps` unverified) |
| `command` | any local generator via a command template, e.g. Stable Audio Open | your model's licence | wiring tested only by design |
| `file` / `"file"` on a cue | library sounds | per library | tested |
- `moss` install (own venv; not part of `install.sh`): `git clone https://github.com/OpenMOSS/MOSS-TTS && pip install -e MOSS-TTS/moss_soundeffect_v2` (CUDA build per its README; on a Mac drop the cu128 extra and set `MOSS_DEVICE=mps TORCHDYNAMO_DISABLE=1`). Model: https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0
- Stable Audio Open (1.0 / Small) is open weights under the Stability AI Community License: free commercial use only under USD 1M annual revenue, with registration. Not open source; check before use.
- Non-commercial, avoid for paid work: AudioLDM 2 (CC BY-NC-SA), AudioGen (CC BY-NC), TangoFlux (research only).
- Libraries: Freesound with the CC0 filter (no attribution), Sonniss GDC bundles (royalty-free; read the bundle licence). Note the licence of each file in the cue's `event` or a sidecar.
- `make_ambient.py` makes free procedural fire and night beds.

## Sources
- Crunchyroll, How anime voice over and music get made (2023): https://www.crunchyroll.com/news/deep-dives/2023/3/23/feature-how-anime-voice-over-and-music-get-made
- ANN Answerman, Where do anime sound effects come from? (2018): https://www.animenewsnetwork.com/answerman/2018-02-05/.127376
- Pro Sound Effects, Sound editing in sync: https://blog.prosoundeffects.com/sound-editing-in-sync-tutorial
- 344 Audio, Spotting session: https://www.344audio.com/post/article-5-things-to-discuss-in-a-sound-design-spotting-session
- Isolate Audio, Mixing dialogue, ambience and effects: https://isolate.audio/articles/film-sound-design
- Bounce Color, SFX without drowning dialogue: https://www.bouncecolor.com/blogs/blogs/cinematic-sfx-clear-dialogue
- Stability AI licence: https://stability.ai/license ; open audio model licences: https://mjrfx.com/field-notes/open-audio-models
