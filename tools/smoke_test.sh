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
  case "$(basename "$s")" in mvlib.py|_vq.py|audiolib.py|el_api.py|extract_tools.py|analyze_song.py|objpath.py) continue;; esac
  "$PYC" "$s" --help >"$W/h" 2>&1 || bad "--help $(basename "$s")"
done; ok "--help on every tool (failures listed above)"
ffmpeg -v error -f lavfi -i "testsrc2=s=640x360:r=24:d=2" -f lavfi -i "sine=f=440:d=2" -shortest -c:v libx264 -pix_fmt yuv420p -c:a aac "$W/t.mp4"
run "probe a test clip" "$PYC" -c "import sys; sys.path.insert(0,'$T'); from mvlib import probe; p=probe('$W/t.mp4'); assert p['frames']==48, p"
run "anime face cascade (sync_check.py)" "$PYC" -c "import cv2; c=cv2.CascadeClassifier('$R/models/lbpcascade_animeface.xml'); assert not c.empty()"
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
# object compositing (offline, synthetic): green sprite -> key -> guide -> composite (telea removal) -> checks
"$PYC" - "$W" <<'PYEOF' >"$W/oc.log" 2>&1
import sys, json, cv2, numpy as np, subprocess
W = sys.argv[1]
g = np.zeros((60, 400, 3), np.uint8); g[:] = (0, 255, 0); cv2.rectangle(g, (40, 22), (360, 38), (40, 60, 140), -1)
cv2.imwrite(f"{W}/obj_green.png", g)
w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "640x360", "-r", "24",
                      "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "12", f"{W}/base.mp4"], stdin=subprocess.PIPE)
for i in range(30):
    f = np.full((360, 640, 3), 150, np.uint8); cv2.circle(f, (520, 250), 60, (90, 120, 90), -1)
    cv2.rectangle(f, (100, 172), (300, 182), (40, 60, 140), -1)  # the "model's" object, never leaves
    w.stdin.write(f.tobytes())
w.stdin.close(); w.wait()
spec = {"canvas": [640, 360], "fps": 24, "object": {"sprite": "obj.png", "length_px": 200, "orient": "tangent"},
        "path": {"type": "line", "start": [200, 177], "end": [760, 177]},
        "timing": {"start_frame": 10, "frames": 6, "first_frame_at_start": False},
        "blur": {"samples": 6, "shutter": 0.6}, "streak": {"opacity": 0.5, "width_px": 2, "length_frames": 1},
        "remove": {"frames": [10, 29], "polyline": [[90, 177], [310, 177]], "width_px": 24, "method": "telea"},
        "removal_check": {"object_frame": 9, "frames": [10, 29]}}
json.dump(spec, open(f"{W}/path.json", "w"))
PYEOF
run "key_object.py" "$PYC" "$T/key_object.py" "$W/obj_green.png" --out "$W/obj.png" --trim
run "path_guide.py" "$PYC" "$T/path_guide.py" "$W/path.json" --chroma 0,255,0 --out "$W/guide.png" --plan "$W/plan.json"
run "composite_object.py (procedural, telea)" "$PYC" "$T/composite_object.py" "$W/path.json" --base "$W/base.mp4" --out "$W/comp.mp4" --clean-out "$W/clean.mp4" --layer-out "$W/layer"
run "check_path_motion.py (layer + frame difference)" bash -c "'$PYC' '$T/check_path_motion.py' '$W/path.json' --layer '$W/layer' --out '$W/c1.json' && '$PYC' '$T/check_path_motion.py' '$W/path.json' --video '$W/comp.mp4' --reference '$W/clean.mp4' --out '$W/c2.json'"
run "check_composite.py" "$PYC" "$T/check_composite.py" "$W/path.json" --base "$W/base.mp4" --clean "$W/clean.mp4" --comp "$W/comp.mp4" --layer "$W/layer" --out "$W/c3.json"
run "check_composite.py flags an unremoved object" bash -c "! '$PYC' '$T/check_composite.py' '$W/path.json' --base '$W/base.mp4' --clean '$W/base.mp4' --out '$W/c4.json' >/dev/null"
rm -rf "$W"
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
