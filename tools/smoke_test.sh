#!/usr/bin/env bash
# Quick check that the tools, venvs and weights work. Prints PASS/FAIL per step; exit 1 on any FAIL.
set -uo pipefail
R=${ANIME_STUDIO:-/workspace/anime-studio}; T="$R/tools"; PYC="$R/envs/core/bin/python"
export PATH="$HOME/bin:$PATH"
W=$(mktemp -d); fail=0
ok() { echo "PASS  $1"; }; bad() { echo "FAIL  $1"; fail=1; }
run() { local name=$1; shift; if "$@" >"$W/log" 2>&1; then ok "$name"; else bad "$name"; tail -5 "$W/log"; fi; }
run "ffmpeg+ffprobe+libx264" bash -c 'ffprobe -version >/dev/null && [[ "$(ffmpeg -hide_banner -encoders)" == *libx264* ]]'
run "ffmpeg filters (minterpolate, sidechaincompress, loudnorm, ebur128)" bash -c 'f=$(ffmpeg -hide_banner -filters); [[ "$f" == *" drawtext "* ]] || echo "note: no drawtext (static builds); qa_sheet.sh labels off, use sheet_frames.py"; for x in minterpolate sidechaincompress loudnorm ebur128; do [[ "$f" == *" $x "* ]] || { echo missing $x; exit 1; }; done'
run "core imports" "$PYC" -c 'import cv2, numpy, scipy, PIL, rembg, torch, librosa, soundfile, faster_whisper, requests'
for s in "$T"/*.py; do
  case "$(basename "$s")" in mvlib.py|_vq.py|audiolib.py|el_api.py|extract_tools.py|analyze_song.py) continue;; esac
  "$PYC" "$s" --help >"$W/h" 2>&1 || bad "--help $(basename "$s")"
done; ok "--help on every tool (failures listed above)"
ffmpeg -v error -f lavfi -i "testsrc2=s=640x360:r=24:d=2" -f lavfi -i "sine=f=440:d=2" -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac "$W/t.mp4"
run "probe a test clip" "$PYC" -c "import sys; sys.path.insert(0,'$T'); from mvlib import probe; p=probe('$W/t.mp4'); assert p['frames']==48, p"
run "LaMa weight loads" "$PYC" -c "import torch; torch.jit.load('$R/models/big-lama.pt', map_location='cpu')"
"$PYC" -c "import cv2,numpy as n; i=n.full((360,480,3),235,n.uint8); cv2.circle(i,(240,190),90,(40,60,200),-1); cv2.rectangle(i,(200,60),(280,110),(30,30,30),-1); cv2.imwrite('$W/panel.png',i)"
run "BiRefNet cut-out (downloads ~1 GB on first run)" "$PYC" "$T/cutout.py" "$W/panel.png" --mask "$W/m.png" --cutout "$W/c.png"
run "LaMa clean plate" "$PYC" "$T/clean_plate.py" "$W/panel.png" "$W/m.png" --output "$W/plate.png" --model "$R/models/big-lama.pt"
run "faster-whisper loads (downloads the small model on first run)" "$PYC" -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
printf '{"duration": 2, "cues": [{"id": "tone", "t": 0.5, "prompt": "test", "dur": 0.4, "sync": "peak"}]}' > "$W/cues.json"
run "make_sfx.py command provider + stem (offline)" bash -c "'$PYC' '$T/make_sfx.py' gen --cues '$W/cues.json' --provider command --cmd 'ffmpeg -v error -y -f lavfi -i sine=f=660:d={seconds} {out}' && '$PYC' '$T/make_sfx.py' stem --cues '$W/cues.json' --out '$W/sfx.wav' && test -s '$W/sfx.wav'"
if [ -x "$R/envs/song/bin/python" ]; then
  run "song venv imports" "$R/envs/song/bin/python" -c 'import demucs, stable_whisper, librosa, torch'
  run "analyze_song.py --help (song venv)" "$R/envs/song/bin/python" "$T/analyze_song.py" --help
fi
[ -x "$R/hf/node_modules/.bin/hyperframes" ] && run "hyperframes CLI" env PATH="$R/node22/bin:$PATH" "$R/hf/node_modules/.bin/hyperframes" --version
rm -rf "$W"
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
