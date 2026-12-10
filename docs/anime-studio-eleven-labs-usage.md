# ElevenLabs usage

Tags on findings: [V] verified by docs and our own test, [D] docs only, [U] unverified, plus the date. Add new findings the same way.

## Access and safety
- Key only from env `ELEVENLABS_API_KEY`. Never print, log, write or commit it. If it is missing, ask the user to add it as a secret for the bot; never ask them to paste it into chat.
- Credit meter: the `character-cost` response header on TTS and SFX (the tools print it). `el_voices.py --credits` shows tier, used and limit.
- The key may need per-feature permissions (music needs `music_generation`).
- Run one request at a time; two in parallel can give 429 `system_busy` (the tools retry).

## Terms
Review ElevenLabs' terms yourself: https://elevenlabs.io/terms-of-use (music: https://elevenlabs.io/music-terms). The skills do not summarise them; ask the user which plan they have if it matters to them.

## Choosing voices (the user picks; there are no defaults)
1. List the voices on the account, premade ones included: `$PY $T/el_voices.py` (id, name, category, gender/age/accent/description/use-case labels). Premade voices are free to use on every plan.
2. Optionally search the shared Voice Library: `$PY $T/el_voices.py --shared "calm woman, warm" --gender female`. Shared voices usually have to be added to the account library (website: Voice Library → Add) before TTS can use them; `free_users_allowed` shows whether free plans may use them.
3. Show the user a short list per character (2–4 candidates with name and labels) and let them choose. If they want to hear them, make one short test line per candidate (~15 credits each on v4) and send the files.
4. Record the chosen voice id per character in the project notes, and reuse it for every line of that character.

## Text to speech
`$PY $T/el_tts.py --voice VOICE_ID --text "[softly, relieved] They finally bloomed." --out takes/l1_a.mp3 --log takes/log.jsonl`
- `eleven_v4` (default): audio tags, 90+ languages, up to 10,000 chars. Billed about 0.4 credits per character including tags on Starter [V 2026-12-04; docs say 1]. In the test, three short lines cost 16, 15 and 14 credits. `eleven_v3`: similar, 5,000 chars. Multilingual v2: no tags, best number normalisation. Flash / Turbo: half price, for drafts.
- Stability: 0.0 expressive (follows tags best, default), 0.5 natural, 1.0 robust.
- 2–3 takes per line; takes of the same line vary about ±0.3 s.

## Audio tags (v4, v3)
- In square brackets before the words they colour, or after for reactions (`This is hard. [sighs]`). Not spoken [V]. Describe the VOICE: `[low, gravelly voice]`, `[whispers]`, `[nervously]`, `[deadpan]`, free text like `[low, steady voice, restrained urgency]`. Non-verbal: `[laughs]`, `[sighs]`, `[exhales]`. Pauses: `[short pause]` ≈ 0.85–1.0 s, a mid-sentence `...` ≈ 0.7 s [V 2026-12-04].
- Measured on v4 [V]: `[whispers]` −27 LUFS vs −22 plain; `[shouting]` −18.
- No SSML `<break>` on v3/v4. Spell out numbers and dates.
- For lip-sync, keep lines short and avoid extra pauses: the line must fit the generated mouth span (anime-studio-comic-page-to-anime-scene, step g).

## Sound effects and ambience
`$PY $T/el_sfx.py --prompt "rooftop at dusk, distant city traffic hum, light wind, ambience" --duration 20 --loop --out sfx/bed.mp3`
- With `duration` set: 10 credits per second (min 0.5 s); auto duration is a flat 50 [V]. A 30 s bed costs 300.
- Prompt: concrete source + action, material, space, one audio term (impact, whoosh, ambience, one-shot, loop).
- Short takes can come back near-silent: QA every take (silence share, clipping), loudness-normalise and limit. The same prompt gives different variations.
- `make_ambient.py` (procedural, free) is the no-credit alternative for fire and night beds.
- Cue-sheet SFX for a scene: `make_sfx.py gen` uses this API by default (`--provider elevenlabs`, model `eleven_text_to_sound_v2`, `prompt_influence` 0.5, duration 1.3× the cue). Billing matched 10 credits per requested second, rounded (0.52 s → 5, 0.78 s → 8, 1.17 s → 12) [V 2026-12-10]; 16 cues for a 21 s scene cost about 300 credits plus retakes. Takes with a peak under −30 dBFS were weak (a faint thud, a noisy splat); a more concrete prompt ("loud dull thump with a leathery slap, close-up foley impact") fixed both. Raw peaks ranged −34 to −0.5 dBFS, so level every take. Sparse sounds (drips, about 4% active) fail a percent-silent check; judge the share of audible moments instead, and retake clipped takes. Recipe: `docs/recipes/sfx-foley.md`.

## Music
`/v1/music` costs about 12.5 credits per requested second [V], 3–600 s, with plan-specific monthly minute caps. Read the music terms (https://elevenlabs.io/music-terms) yourself before using it.

## More detail
The reference below has the full audio-tag catalogue with measured pauses, model billing, the very-short-SFX method (request 1.3×, trim at −40 dB), QA checks (near-silence, tonal combs, clipping, the lossy-encode peak), loop seams, music parameters, the credit-meter lag, voices API, dos and don'ts and open questions.

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/el_api.py`
- `$ANIME_STUDIO/tools/el_voices.py`
- `$ANIME_STUDIO/tools/el_tts.py`
- `$ANIME_STUDIO/tools/el_sfx.py`

## Reference: measured details (read when the short rules above are not enough)

### Access, credits and the meter
- `/v1/user/subscription` (`character_count`, `character_limit`) can lag the `character-cost` headers by seconds to a minute (seen 2026-11-03), and has also matched them at once (2026-12-04, 2026-12-10). Use the headers per call and the subscription endpoint for totals only.
- `/v1/music` returns no cost header, only `song-id`; compute music cost from the requested length.
- Keys carry per-feature permissions: music needs `music_generation` (otherwise 401 `missing_permissions`), the history endpoints need `speech_history_read`. Ask the user to enable a permission rather than working around it.
- Plan limits, credit allowances and licence terms differ per plan and change over time. Ask the user which plan they have and read the current terms; never assume them.

### Models and billing (per character, tags included)
- `eleven_v4`: tags, IPA in `/slashes/`, dialogue, 90+ languages (Danish included), up to 10,000 chars. Billed about 0.4 credits per character on a paid plan [V 2026-12-04: 31 credits for 78 chars, 58/145, 50/124]; the docs say 1.
- `eleven_v3`: tags, up to 5,000 chars, 1 credit per character [V].
- Multilingual v2: 1 per character, no tags, the best number normalisation, and the only model with `style` and speaker boost.
- Half price (0.5 per character): v4 Turbo, v3 Conversational, Flash v2.5 / Turbo. Good for drafts; Flash mangles numbers and dates, so spell them out.
- Audio tags count as characters.

### Audio tag catalogue (v4 and v3 only; not Multilingual v2 or Flash)
- Placement: directly before the words they colour, or after for reactions (`This is hard. [sighs]`). Tags are not spoken [V].
- Describe the VOICE, not an action or a scene: `[low, gravelly voice]`, not `[growl]`. Avoid non-audio tags such as `[standing]` or `[music]`; they can turn into sound effects.
- Delivery [D]: `[whispers]`, `[sarcastic]`, `[curious]`, `[excited]`, `[crying]`, `[angry]`, `[sad]`, `[deadpan]`, `[nervously]`; free text such as `[Low, steady voice, restrained urgency]` works.
- Non-verbal [D]: `[laughs]`, `[sighs]`, `[exhales]`, `[inhales deeply]`, `[clears throat]`, `[gulps]`.
- Pauses: `[short pause]`, `[long pause]`; dialogue as `Speaker 1: [tag] ...` via Text-to-Dialogue.
- Measured on v4, same line [V 2026-12-04]: `[whispers]` −27.2 LUFS vs −22.4 plain; `[shouting]` −17.9; `[sighs]` plus an ellipsis added 1.75 s; `[short pause]` ≈ 0.85–1.0 s; a mid-sentence `...` ≈ 0.7 s. `[shaky, breathless]` gives mostly unvoiced, breathy speech, about 2 dB quieter after loudness normalising. v3's whisper is much weaker by level than v4's.
- CAPS give a small emphasis; `...` gives a pause or weight. No SSML `<break>` on v3/v4.
- Stability presets on v3/v4 [U]: Creative 0.0 (most expressive, follows tags best), Natural 0.5, Robust 1.0. `style` and speaker boost exist only on Multilingual v2.

### Sound effects (`eleven_text_to_sound_v2`)
- Parameters: `duration_seconds` 0.5–30, `prompt_influence` 0–1 (0.5–0.6 worked for beds and cues), `loop` for ambience; WAV 48 kHz only for non-looping output.
- Billing [V]: with `duration_seconds` set, 10 credits per second rounded (0.52 s = 5, 1.17 s = 12, 2.86 s = 29), minimum 0.5 s (5 credits); auto duration is a flat 50. 242 short one-shots averaged about 9 credits each; a 30 s bed costs 300; about 16 cues per 20 s of action cost about 300 plus retakes.
- **Very short one-shots (method):** request about 1.3× the target length (at least 0.5 s). Trim the start where the signal first rises above −40 dB relative to the take's peak, then cut or pad to the exact length and add a short fade. This worked down to 0.03 s clicks. Short fixed durations can come back near-silent (about 7% of takes failed QA twice), so always QA.
- A bad short take can be quiet noise rather than silence (peak about −34 dBFS): treat a peak under −30 dBFS as failed and reword it more concretely ("loud dull thump with a leathery slap, close-up foley impact, one-shot").
- The same prompt gives clearly different variations. Creature vocals are hit-or-miss compared with foley; layer complex scenes from several simple takes.

### QA checks for every generated take
- **Near-silence:** more than 50% of frames below −60 dBFS = failed. Sparse sounds (drips, about 4% active) fail this, so judge them by the share of audible moments instead.
- **Tonal comb or buzz:** a narrow, evenly spaced set of spectral peaks that the prompt did not ask for. Bells, horns and chimes are naturally tonal; exempt them.
- **Clipping:** retake clipped takes rather than repairing them.
- **Peak after lossy encoding:** decode the final Vorbis (or other lossy) file and measure its true peak; re-encoding can add about +0.7 dB. Lower the gain until the decoded peak is at or below −1.05 dBFS.
- **Levels:** raw takes ranged from −45 to −8 LUFS and from −34 to −0.5 dBFS peak: loudness-normalise and limit every take.

### Loops
- Ambience beds: `loop` plus repeating the take worked.
- Music has no loop option: search for a loop point (match mel-spectrogram features between the candidate end and the start), join with an equal-power crossfade of about 0.5 s, then listen to and measure the seam.

### Music (`/v1/music`)
- `music_v1`: a flat 12.5 credits per requested second [V], 3–600 s. Monthly minute caps per plan are usually the real limit, not credits.
- `force_instrumental` only works with a plain prompt; `seed` only works with a `composition_plan`.
- Newer models `music_v2` and `music_v2_5` exist [D]; a composition plan can reuse sections of an earlier song by `song_id` [D].
- Short requests come back longer than asked (4 s became 9 s) and takes start with an intro: trim, and plan cues longer than needed.
- Read the music terms yourself before using music in a product.

### Voices (API)
- `/v1/voices` lists the account's voices including about 21 premade voices with descriptive names (e.g. George narrative, Callum trickster, Harry warrior, Lily actress, Bill mature, Brian deep). Premade voices are free to use.
- Shared Voice Library: `GET /v1/shared-voices?search=...` with `gender`, `page_size`, `sort=usage_character_count_1y`; results carry `free_users_allowed`. Using a shared voice probably needs adding it to the account library first [U].
- Voice design and cloning were blocked on the free plan; not re-tested on paid plans [U].

### Quality notes (not verified by listening unless stated)
- Emotional narration is about on par with Qwen3-TTS and probably better than Kokoro; the biggest gain over local models is creature SFX.
- ElevenLabs Music is not always better than procedural music (Python MIDI with FluidSynth and the MuseScore_General soundfont, SuperCollider NRT, ffmpeg); try both when music matters.

### Dos and don'ts
- DO: v4 for expressive lines; Flash or v4 Turbo for half-price drafts; read `character-cost` on every call; set `duration_seconds` on SFX to save credits; QA every take; budget music against the plan's monthly minutes.
- DON'T: SSML breaks on v3/v4; vague tags that sound like sound effects; output from a plan whose licence doesn't allow the intended use; printing or logging the key.

### Open questions
Danish quality; Text-to-Dialogue and voice design on paid plans; `eleven_text_to_sound_v3` quality; whether `music_v2` composition plans give stems that stay in sync with a base track.
