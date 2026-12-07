# Song analysis

Needs the song venv: `bash $ANIME_STUDIO/tools/setup_envs.sh --song` (about 2.5 GB, plus Demucs and Whisper weights on first run, about 2 GB in `~/.cache`). Put outputs under `/workspace/<project>/analysis/`. Only analyse audio the user owns or has the rights to use.

## Run
```bash
S=$ANIME_STUDIO/envs/song/bin/python; T=$ANIME_STUDIO/tools
$S $T/analyze_song.py song.wav lyrics.txt analysis --model medium [--style style.txt] [--alias gonna=gonna]
```
Options: `--fps 24`, `--sections N`, `--no-demucs`, `--lang en`, `--verify-model small`, `--no-verify`, `--no-redetect`, `--alias word=spelling` (repeatable, for slang or names Whisper spells differently; the report keeps the original). Pass `-` instead of a lyrics file to transcribe with Whisper. `--model small` is faster and fine for clear vocals.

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

Accuracy on a real 52-line test song: clean line starts within 0.28 s of the vocal onset for 90% of lines (median 0). Bar lines may be off by a beat. All timestamps are reference points: plan the cuts with anime-studio-editing-craft.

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
