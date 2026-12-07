#!/usr/bin/env bash
# Build a synthetic 24 s "song" with KNOWN ground truth to test analyze_song.py:
#   120 BPM kick/click + bass, 4 spoken lines starting at 4, 8, 12, 16 s, a dead stop (silence) 19.0-21.0 s.
# Usage: make_test_song.sh <outdir> [wav1 "text1" wav2 "text2" wav3 "text3" wav4 "text4"]
# Voices: the 4 given WAVs (e.g. existing voice WAVs), else the first TTS found: macOS `say` -> `piper` (PIPER_VOICE=voice.onnx) -> `espeak-ng`.
# Writes: song.wav, lyrics.txt (with [section] tags), expected.json. All content is generated; no copyrighted audio.
set -euo pipefail
if [[ "${1:-}" == "-h" || "${1:-}" == "--help" || $# -lt 1 ]]; then sed -n 2,6p "$0"; exit 0; fi
OUT="$1"; shift; mkdir -p "$OUT"
LINES=("The city lights are calling" "We dance until the morning" "Every window shining bright" "Hold the moment one more night")
GIVEN=()
if [[ $# -eq 8 ]]; then
  for i in 0 1 2 3; do GIVEN[$i]="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; LINES[$i]="$2"; shift 2; done
fi
cd "$OUT"
STARTS=(4 8 12 16)
tts() { # text out.wav
  if command -v say >/dev/null; then say -o "$2.aiff" "$1" && ffmpeg -v error -y -i "$2.aiff" -ar 48000 -ac 1 "$2" && rm "$2.aiff"
  elif command -v piper >/dev/null && [[ -n "${PIPER_VOICE:-}" ]]; then echo "$1" | piper -m "$PIPER_VOICE" -f "$2.raw.wav" 2>/dev/null && ffmpeg -v error -y -i "$2.raw.wav" -ar 48000 -ac 1 "$2" && rm "$2.raw.wav"
  elif command -v espeak-ng >/dev/null; then espeak-ng -w "$2.raw.wav" "$1" && ffmpeg -v error -y -i "$2.raw.wav" -ar 48000 -ac 1 "$2" && rm "$2.raw.wav"
  else echo "no TTS found (install piper-tts or espeak-ng, or run on macOS)"; exit 1; fi }
# music bed: 24 s, kick-like 60 Hz burst on every beat (0.5 s) + 1 kHz tick + bass; muted 19-21 s
ffmpeg -v error -y -f lavfi -i "sine=frequency=60:duration=24:sample_rate=48000" -f lavfi -i "sine=frequency=1000:duration=24:sample_rate=48000" \
  -f lavfi -i "sine=frequency=110:duration=24:sample_rate=48000" \
  -filter_complex "[0]volume='if(lt(mod(t,0.5),0.08),1.0,0)':eval=frame[k];[1]volume='if(lt(mod(t,0.5),0.02),0.3,0)':eval=frame[c];[2]volume=0.15[b];[k][c][b]amix=inputs=3:normalize=0,volume='if(between(t,19,21),0,1)':eval=frame,aformat=channel_layouts=mono" bed.wav
inputs=(-i bed.wav); filt=""; n=1
for i in 0 1 2 3; do if [[ -n "${GIVEN[$i]:-}" ]]; then ffmpeg -v error -y -i "${GIVEN[$i]}" -ar 48000 -ac 1 "v$i.wav"; else tts "${LINES[$i]}" "v$i.wav"; fi; inputs+=(-i "v$i.wav"); ms=$(( ${STARTS[$i]} * 1000 )); filt+="[$n]adelay=${ms}|${ms},volume=1.6[d$n];"; n=$((n+1)); done
ffmpeg -v error -y "${inputs[@]}" -filter_complex "${filt}[0][d1][d2][d3][d4]amix=inputs=5:normalize=0,aformat=channel_layouts=stereo" -ar 44100 -c:a pcm_s16le song.wav
rm -f bed.wav v?.wav
cat > lyrics.txt <<L
[Tempo: 115-125 bpm]
[Verse: spoken over a click]
${LINES[0]}
${LINES[1]}
[Chorus]
${LINES[2]}
${LINES[3]}
[Break: one-bar dead stop]
L
printf '{"bpm":120,"line_starts":[4,8,12,16],"silence":[19.0,21.0],"duration":24}\n' > expected.json
echo "wrote $OUT/song.wav lyrics.txt expected.json"
