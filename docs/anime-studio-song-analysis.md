# Song analysis

Needs the song venv: `bash $ANIME_STUDIO/tools/setup_envs.sh --song` (about 2.5 GB, plus Demucs and Whisper weights on first run, about 2 GB in `~/.cache`). Put outputs under `/workspace/<project>/analysis/`. Only analyse audio the user owns or has the rights to use.

## Run
```bash
S=$ANIME_STUDIO/envs/song/bin/python; T=$ANIME_STUDIO/tools
$S $T/analyze_song.py song.wav lyrics.txt analysis --model medium [--style style.txt] [--alias gonna=gonna]
```
Options: `--fps 24`, `--sections N`, `--no-demucs`, `--lang en`, `--verify-model small`, `--no-verify`, `--no-redetect`, `--alias word=spelling` (repeatable, for slang or names Whisper spells differently; the report keeps the original), `--heard-as variant=word` (repeatable, extra fuzzy matches for re-detection when Whisper hears an odd word as something else). Pass `-` instead of a lyrics file to transcribe with Whisper. `--model small` is faster and fine for clear vocals.

Pipeline: Demucs (htdemucs) separates vocals; stable-ts force-aligns the known lyrics with Whisper; a second free Whisper transcription checks each line; librosa measures tempo, beats, bars, onsets, energy and sections; ffmpeg finds silences. A 4-minute song with `medium` took about 4.5 min on 8 CPU cores. Re-runs into the same folder reuse the stems.

Input: WAV best (lossless, best separation), then M4A, then MP3.

## Lyrics conventions (common to AI song generators and lyric sheets)
- `[...]` is a direction for the singer or song model and is never sung. Every `[...]` span is removed before alignment and kept as metadata.
- `[Name: description]` on its own line starts a section (name = section hint, description stored as a note). A tag with no lyrics under it (e.g. `[Instrumental break]`) is placed in the gap between the surrounding lines.
- `[Tempo: 115-125 bpm]` resolves the octave of the detected tempo into that range; `bpm_raw` keeps the detected value. Half-time tags give `bpm_felt` and felt bars.
- `(...)` is never part of the main line: delivery notes (whispered, echo …) are recorded only; anything else (e.g. `(yeah)`) is an optional background vocal, searched in its line's window, never flagged as missing.
- Generated songs often ignore tagged bar counts and arrangement directions. Structure comes only from the measured audio, with tags as hints. `--style` only copies the style prompt into the report as loose mood context.

## Re-detection of flagged and short spoken lines
Short spoken words over music fail the whole-song alignment. The script bounds consecutive flagged lines by lyric order, tries the window on the mix and stems (raw and enhanced), force-aligns only that text, keeps the best-scoring variant, and finally snaps still-weak lines to vocal-stem energy bursts (`energy_confirmed`; `text_unverified` if the words still can't be read; `no_vocal_energy` if nothing is there). Energy-snapped placement of quiet spoken lines was confirmed by ear as usable. About 2–3 min extra; `--no-redetect` skips it.

Each line gets a rough `delivery` label (whispered / spoken / rapped / sung) from pitch on the vocal stem; trust the lyric tag over the label.

## Failure modes
- Heavy reverb, delay or held notes can stretch a line's last word across an instrumental gap: the script re-places it from the free transcription (`tail_replaced`) or flags `stretched_word` with `end_confident`; cut on `end_confident`.
- Pads and reverb tails leak into the vocal stem (about −20 dB): vocal-stem energy is not proof of singing in a break.
- Repeated hook lines: the aligner may stretch one copy over all repeats. Trust the first occurrence.
- Auto-tuned rap looks sung.

## Outputs
`analysis.json`, `report.md`, `plot.png` (look at it), `lyrics_aligned.srt`, `mix.wav`, `vocals.wav`, stems. Times in seconds and frames. The report has tempo (resolved and raw), tag sections snapped to bars, energy per section, every line (start, vocal-onset start, end, frames, confidence, what Whisper heard, flags), missing or weak lines, ranked cut candidates, silences and energy jumps. Line flags: `low_conf`, `squashed_words`, `too_fast`, `too_long`, `not_heard`, `sung_differently`. For a `squashed_words` line, use the transcription time.

Accuracy on a real 52-line test song: clean line starts within 0.28 s of the vocal onset for 90% of lines (median 0). Bar lines may be off by a beat. All timestamps are reference points: plan the cuts with anime-studio-editing-craft. Detail on lyrics rules, re-detection scoring, failure modes and accuracy is in the reference at the end.

## Self-test with known ground truth
`make_test_song.sh` builds a 24 s, 120 BPM synthetic song with 4 lines at 4, 8, 12 and 16 s and a dead stop at 19–21 s, from 4 given voice WAVs or a local TTS (`say`, `piper`, `espeak-ng`):
```bash
bash $T/make_test_song.sh test_song lines/a.wav "They finally bloomed" lines/b.wav "Told you they would" lines/a.wav "They finally bloomed" lines/b.wav "Told you they would"
$S $T/analyze_song.py test_song/song.wav test_song/lyrics.txt test_song/analysis --model small
$ANIME_STUDIO/envs/core/bin/python $T/check_test_song.py test_song/analysis/analysis.json test_song/expected.json
```
Test result (Dec 2026, CPU, `small`): 46 s, all 4 line starts within 0.18 s, silence found at 18.6–21.0 s, BPM 123 reported (beat-grid median 117.6, within the 2.5 BPM hop-quantisation tolerance), PASS.

Upstreams: Demucs (MIT) https://github.com/facebookresearch/demucs · stable-ts (MIT) https://github.com/jianfch/stable-ts · Whisper (MIT) https://github.com/openai/whisper · librosa (ISC) https://github.com/librosa/librosa

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/analyze_song.py`
- `$ANIME_STUDIO/tools/make_test_song.sh`
- `$ANIME_STUDIO/tools/check_test_song.py`

## Reference: lyrics rules, re-detection and failure modes in detail

### Lyrics rules (detail)
- Every `[...]` span is removed before alignment, including spans in the middle of a line; mid-line spans go to `inline_notes`. Tags are case-insensitive (`[tempo: 138 bpm, ...]` works). A single-value tempo hint picks the closest octave.
- **Half-time:** if the tempo tag says half-time, `bpm` stays the grid tempo and `bpm_felt` = grid/2. Sections and cuts then snap to felt bars of 8 grid beats (4 felt beats); `bars_grid` keeps the 4-beat grid. Drill and trap phrases line up with felt bars (a 16-line verse ≈ 8 felt bars).
- **Parentheses `(...)`:** every span is removed before alignment. Delivery notes (whispered, distant, spoken, harmonies, ad-libs, echo, reverb, choir …) are recorded only as `paren_direction_stripped`. Anything else (e.g. `(yeah)`) is an optional background vocal: it is searched for inside its line's window on the enhanced vocal stem with VAD off and reported as "heard at X" or "not detected"; it is never flagged as missing and never shifts the main line.
- Quotes are dropped for alignment. Slang or names that Whisper spells differently: `--alias word=spelling` (sent to the aligner; the report keeps the original text). If the free transcription hears a word as something else (e.g. a made-up word heard as "low" or "lull"), add `--heard-as variant=word` so re-detection scores those variants as matches.

### Targeted re-detection (how it scores)
1. **Bound by lyric order.** Consecutive flagged lines form a group whose window runs from the end of the previous good line to the start of the next good line, padded 0.5 s (from 0 s for the first lines).
2. **Try variants, keep the best.** The window is cut from the mix, the vocal stem and vocals+other, each raw and enhanced (ffmpeg highpass 150 Hz, lowpass 6 kHz, dynaudnorm, compressor, +4 dB) – 6 variants. Only the group's text is force-aligned with VAD and silence suppression off, and the window is also transcribed freely. Score = 0.5 × confidence + 0.5 × fuzzy match. The best variant wins only if it beats the original; `redetected_by` records it and `redetect_log` keeps every attempt.
3. **Vocal-energy check.** Lines still weak are snapped to vocal-stem energy bursts (> −50 dBFS, ≥ 80 ms) inside the lyric-order bounds (`energy_confirmed`, `energy_snap`). Words Whisper still can't read → `text_unverified`; no vocal energy → `no_vocal_energy`.
- Typical case: short spoken words over music (an intro of one-word calls) get squashed into the wrong place by the whole-song alignment, and the free transcription hallucinates ("thanks for watching"). In a real test such intro bursts were only about −37 dBFS in the vocal stem, under a piano; energy snapping placed them correctly (confirmed by ear) while flagging `text_unverified`. WhisperX on the window is the fallback if the user reports a miss.
- `delivery` comes from pyin on the vocal stem where it is loud: whispered if almost unvoiced (< 15 %), spoken if little voiced or sustained pitch, rapped if the pitch spread is under 1.3 semitones, otherwise sung. A tuned rap voice can look sung, and whispers drenched in reverb or delay look voiced because pads and tails leak into the stem.

### Failure modes (detail)
- **Stretched words:** under heavy reverb or delay, or on held notes, the aligner may stretch a line's last word across seconds, often over an instrumental gap (prob ≈ 0, gap > 2 s or word > 4 s). The script re-places such a word from the free transcription when the same word is heard within 3 s of the previous word (`tail_replaced`); otherwise it flags `stretched_word` and stores `end_confident` = last trusted word + 1 s. Instrumental-tag gaps also use `end_confident`, so a stretched word can't swallow the break.
- **Energy snapping limits:** with long reverb the vocal stem never goes quiet and bursts merge into one block, so snapping may only move a start by ≤ 1 s and extend an end by ≤ 1 s.
- **Tagged bar counts are not obeyed:** a "16-bar" break came out at about 13.3 s (≈ 7.5 grid bars / 3.8 felt bars) and loud, not ambient. Report the measured gap in grid and felt bars; never assume the tag's length.
- **Repeated hooks:** a short line sung 3–4 times can be stretched as one copy over all repeats (`stretched_word`, `too_long`). Trust the first occurrence's timing; check repeated lines (choruses) on the plot.

### Accuracy caveats
- Real 52-line song: 47 lines clean; clean starts agree with the vocal-stem onset (median 0 s, 90% within 0.28 s ≈ 7 frames) and with a run on reconstructed lyrics (median 0.08 s, 90% within 0.6 s). A hard song (reverb, delay, auto-tune, whispers, half-time): 44 of 48 clean, 4 flagged `stretched_word`.
- Flagged lines are real problems, not noise. For `squashed_words`, use the transcription time (a squashed chorus pair moved by about 3–5 s when re-aligned on the mix).
- Word timings are rougher than line timings on stretched sung syllables.
- Bar lines are estimated and may be off by a beat. Tag sections snap to the preceding bar only if it lies after the previous line; otherwise to a beat. Instrumental tags are estimated inside the vocal gap only: use the gap boundaries.
- The automatic similarity sections are coarse; prefer tag sections.

### Runtime
The script sets torch to use all CPU cores. Without that, Whisper ran single-threaded and re-detection took 25 min instead of about 3.5 min. Re-runs into the same folder reuse `vocals.wav`, the stems and `verify_<model>.json`.

### Possible improvements
A dedicated beat tracker (beat_this or madmom), a WhisperX / wav2vec2 alignment option, sections driven directly by the lyric tags.
