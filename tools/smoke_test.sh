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
# qa_gate.py (offline, synthetic): a clean render passes; a black frame, a clipped SFX cue and a missing cue are each flagged
mkdir -p "$W/qa"
"$PYC" - "$W/qa" <<'PYEOF' >"$W/qa/gen.log" 2>&1
import sys, json, subprocess, numpy as np
D = sys.argv[1]; SR = 48000; fps = 24; n = 72
def build(name, bad):
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x180", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", f"{D}/{name}_v.mp4"], stdin=subprocess.PIPE)
    rng = np.random.RandomState(1)
    for i in range(n):
        f = np.full((180, 320, 3), 120, np.uint8); f[:, :, 1] = 90 + abs((i * 2) % 60 - 30)
        x = 20 + i * 4; f[60:120, x:x + 40] = (30, 60, 200); f += rng.randint(0, 6, f.shape).astype(np.uint8)
        if bad and i == 30: f[:] = 0                                   # one black frame mid-shot
        w.stdin.write(f.tobytes())
    w.stdin.close(); w.wait()
    t = np.arange(int(SR * n / fps)) / SR; x = np.zeros_like(t)
    def tone(t0, d, amp, hz):
        k = (t >= t0) & (t < t0 + d); x[k] += amp * np.sin(2 * np.pi * hz * t[k]) * np.minimum(1, (t[k] - t0) / 0.005)
    tone(0.5, 0.5, 0.3, 220)                                           # cue "ok": healthy
    tone(1.0, 0.5, 3.0 if bad else 0.3, 330)                           # cue "clip": over full scale when bad
    if not bad: tone(2.0, 0.5, 0.3, 440)                               # cue "gone": missing when bad
    x = np.clip(x, -1, 1).astype(np.float32); open(f"{D}/{name}_sfx.raw", "wb").write(np.stack([x, x], 1).tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", f"{D}/{name}_sfx.raw", f"{D}/{name}_sfx.wav"], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{D}/{name}_v.mp4", "-i", f"{D}/{name}_sfx.wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                    "-b:a", "192k", "-shortest", f"{D}/{name}.mp4"], check=True)
    json.dump({"cues": [{"id": "ok", "t": 0.5, "dur": 0.5, "prompt": "x"}, {"id": "clip", "t": 1.0, "dur": 0.5, "prompt": "x"},
                        {"id": "gone", "t": 2.0, "dur": 0.5, "prompt": "x"}]}, open(f"{D}/cues.json", "w"))
    json.dump({"fps": fps, "size": [320, 180], "shots": [{"id": "A", "src": f"{name}_v.mp4", "frames": n}],
               "sfx": {"path": f"{name}_sfx.wav", "cues": "cues.json"}}, open(f"{D}/{name}.json", "w"))
build("good", False); build("bad", True)
PYEOF
run "qa_gate fixtures (synthetic render, good and bad)" test -s "$W/qa/bad.mp4"
QG="$PYC $T/qa_gate.py --only length,black,frozen,duplicates,picture_pops,sfx"
run "qa_gate.py passes a clean render" bash -c "cd '$W/qa' && $QG --config good.json --video good.mp4 --out good_qa"
cat >"$W/qa/assert_bad.py" <<'PYEOF'
import json
r = json.load(open("bad_qa.json")); L = r["look_at"]; txt = " | ".join(f"{x['check']}:{x['start_frame']}:{x['reason']}" for x in L)
assert r["overall"] == "fail", r["overall"]
assert any(x["check"] == "black" and x["start_frame"] <= 30 <= x["end_frame"] for x in L), txt
assert any(x["check"] == "sfx" and "cue clip" in x["reason"] and "clipping" in x["reason"] for x in L), txt
assert any(x["check"] == "sfx" and "cue gone" in x["reason"] for x in L), txt
assert not any(x["check"] == "sfx" and "cue ok" in x["reason"] for x in L), txt
PYEOF
run "qa_gate.py flags the black frame, the clipped cue and the missing cue (exit 1)" bash -c "cd '$W/qa' && ! $QG --config bad.json --video bad.mp4 --out bad_qa >/dev/null && '$PYC' assert_bad.py"
rm -rf "$W"
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
