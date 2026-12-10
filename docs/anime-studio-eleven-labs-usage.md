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

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/el_api.py`
- `$ANIME_STUDIO/tools/el_voices.py`
- `$ANIME_STUDIO/tools/el_tts.py`
- `$ANIME_STUDIO/tools/el_sfx.py`
