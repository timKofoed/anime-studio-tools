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
run "core imports" "$PYC" -c 'import cv2, numpy, scipy, PIL, rembg, torch, librosa, soundfile, faster_whisper, requests, mediapipe'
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
# automation tools (offline, synthetic): shotlist, build_scene, spot_sfx, make_sfx anchors + duck, check_plates,
# check_refs, qa_autofix, delivery_note, run_episode.sh
mkdir -p "$W/au"
"$PYC" - "$W/au" <<'PYEOF' >"$W/au/gen.log" 2>&1
import sys, json, subprocess, cv2, numpy as np
D = sys.argv[1]; SR = 48000
def video(name, n, draw):
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "320x180", "-r", "24", "-i", "-",
                          "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "10", f"{D}/{name}.mp4"], stdin=subprocess.PIPE)
    for i in range(n): w.stdin.write(draw(i).tobytes())
    w.stdin.close(); w.wait()
rng = np.random.RandomState(0); bg = cv2.GaussianBlur(rng.randint(60, 200, (180, 320, 3)).astype(np.uint8), (0, 0), 3)
def square(i):   # still until frame 12, fast move until 24, then still (onset ~12, impact ~24)
    f = bg.copy(); x = 40 + 12 * min(max(i - 12, 0), 12); f[70:110, x:x + 40] = (30, 40, 220); return f
video("move", 48, square); video("calm", 48, lambda i: bg.copy())
t = np.arange(int(1.0 * SR)) / SR; v = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
import wave
for name, x in (("line", v), ):
    with wave.open(f"{D}/{name}.wav", "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes((x * 32767).astype("<i2").tobytes())
json.dump({"title": "smoke", "fps": 24, "size": [320, 180], "style": "anime look", "total_frames": 90,
           "characters": {"A": {"name": "Ana", "look": "girl in a red coat"}}, "settings": {"room": {"look": "small room", "ambience": "hum"}},
           "ambience": {"hum": {"kind": "night"}}, "lines": {"L1": {"speaker": "A", "text": "[calm] Hello there.", "wav": "line.wav"}},
           "shots": [{"id": "S1", "kind": "action", "clip": "move.mp4", "characters": ["A"], "setting": "room", "action": "a box slides", "frames": 46},
                     {"id": "S2", "kind": "vo", "clip": "calm.mp4", "line": "L1", "setting": "room", "voice_offset": 0.3}]},
          open(f"{D}/shotlist.json", "w"), indent=1)
# viseme plates: a textured face, closed mouth in the reference; plate A is left unchanged (must be flagged)
face = cv2.GaussianBlur(np.random.RandomState(2).randint(40, 220, (256, 256, 3)).astype(np.uint8), (0, 0), 4)
cv2.circle(face, (90, 90), 14, (20, 20, 20), -1); cv2.circle(face, (166, 90), 14, (20, 20, 20), -1)
def mouth(ax): f = face.copy(); cv2.ellipse(f, (128, 180), ax, 0, 0, 360, (40, 30, 120), -1); return f
import os; os.makedirs(f"{D}/plates", exist_ok=True); cv2.imwrite(f"{D}/plates/ref_face.png", mouth((40, 3)))
for k, ax in {"M": (40, 3), "N": (40, 5), "A": (40, 3), "I": (40, 10), "U": (12, 14), "E": (36, 18), "O": (24, 26)}.items():
    cv2.imwrite(f"{D}/plates/{k}.png", mouth(ax))
# refs: a sheet and an RGBA cut-out of the same figure, and one of a wrong colour
sheet = np.full((300, 200, 3), 250, np.uint8); cv2.rectangle(sheet, (60, 40), (140, 260), (40, 40, 200), -1); cv2.circle(sheet, (100, 40), 30, (150, 190, 230), -1)
cv2.imwrite(f"{D}/sheet.png", sheet)
cut = np.zeros((300, 200, 4), np.uint8); cut[:, :, :3] = sheet; cut[:, :, 3] = (np.abs(sheet.astype(int) - 250).max(2) > 40) * 255
cv2.imwrite(f"{D}/cut.png", cut); bad = cut.copy(); bad[:, :, :3] = (200, 160, 30); cv2.imwrite(f"{D}/cut_bad.png", bad)
PYEOF
A="$W/au"
run "shotlist.py validate + prompts" bash -c "cd '$A' && '$PYC' '$T/shotlist.py' validate shotlist.json --out v.json >/dev/null && '$PYC' '$T/shotlist.py' prompts shotlist.json --out p.json && '$PYC' -c \"import json; p=json.load(open('p.json'))['prompts']; assert len(p)==2 and p[0]['prompt'].startswith('anime look'), p\""
run "shotlist.py validate rejects a bad shotlist" bash -c "cd '$A' && '$PYC' -c \"import json; d=json.load(open('shotlist.json')); d['shots'][1]['line']='L9'; json.dump(d, open('bad_sl.json','w'))\" && ! '$PYC' '$T/shotlist.py' validate bad_sl.json >/dev/null"
run "build_scene.py (action + vo shot, ambience bed, total_frames)" bash -c "cd '$A' && '$PYC' '$T/build_scene.py' --shotlist shotlist.json --lipsync ls --out scene.json --bed bed.wav >/dev/null && '$PYC' -c \"import json; s=json.load(open('scene.json')); f=[x['frames'] for x in s['shots']]; assert f==[46,44] and s['shots'][1]['voice']['offset']==0.3 and s['ambient'], s\""
run "spot_sfx.py finds the start and the stop of a moving square" bash -c "cd '$A' && '$PYC' '$T/spot_sfx.py' propose --scene scene.json --video move.mp4 --out prop.json >/dev/null && '$PYC' -c \"import json; c=json.load(open('prop.json'))['cues']; f=[x['frame'] for x in c if x['shot']=='S1']; assert any(abs(x-12)<=2 for x in f) and any(abs(x-24)<=2 for x in f), f\""
run "make_sfx.py stem: shot+frame anchors and ducking under the voice" bash -c "cd '$A' && printf '{\"cues\": [{\"id\": \"hit\", \"shot\": \"S2\", \"frame\": 12, \"prompt\": \"t\", \"dur\": 0.4}]}' > ac.json && '$PYC' '$T/make_sfx.py' gen --cues ac.json --provider command --cmd 'ffmpeg -v error -y -f lavfi -i sine=f=660:d={seconds} {out}' >/dev/null && '$PYC' '$T/make_sfx.py' stem --cues ac.json --out a0.wav --scene scene.json >/dev/null && '$PYC' '$T/make_sfx.py' stem --cues ac.json --out a6.wav --scene scene.json --duck-db 6 >/dev/null && '$PYC' -c \"
import sys; sys.path.insert(0, '$T'); import numpy as n, soundfile as sf
a, r = sf.read('a0.wav'); b, _ = sf.read('a6.wav'); m = n.abs(a).max(1); k = n.nonzero(m > 0.01)[0][0] / r
assert abs(k - (46 + 12) / 24) < 0.06, k
i = int(2.6 * r); g = 20 * n.log10(n.abs(b[i:i + 4800]).max() / n.abs(a[i:i + 4800]).max()); assert -7 < g < -5, g\""
run "check_plates.py lists the unchanged plate A to regenerate" bash -c "cd '$A' && ! '$PYC' '$T/check_plates.py' --plates plates --out plates.json >/dev/null && '$PYC' -c \"import json; r=json.load(open('plates.json')); assert r['regenerate']==['A'], r['regenerate']\""
run "check_refs.py passes a matching cut-out, fails a wrong one" bash -c "cd '$A' && '$PYC' -c \"import json; d=json.load(open('shotlist.json')); d['characters']['A'].update(sheet='sheet.png', cutout='cut.png'); json.dump(d, open('sl_r1.json','w')); d['characters']['A']['cutout']='cut_bad.png'; json.dump(d, open('sl_r2.json','w'))\" && '$PYC' '$T/check_refs.py' --shotlist sl_r1.json --out r1 >/dev/null && ! '$PYC' '$T/check_refs.py' --shotlist sl_r2.json --out r2 >/dev/null"
run "qa_autofix.py: cut fade for a click at a cut, frozen tail trimmed" bash -c "cd '$A' && printf '{\"overall\": \"fail\", \"checks\": {\"audio_pops\": {\"status\": \"fail\", \"items\": [{\"start_frame\": 46, \"end_frame\": 46, \"reason\": \"audio click at the cut into S2 (step 0.5, 9x the surrounding)\", \"severity\": \"fail\"}]}, \"frozen\": {\"status\": \"review\", \"items\": [{\"start_frame\": 80, \"end_frame\": 89, \"reason\": \"picture frozen for 10 frames\", \"severity\": \"review\"}]}}}' > fq.json && '$PYC' '$T/qa_autofix.py' --scene scene.json --qa fq.json --out scene_fix.json >/dev/null && '$PYC' -c \"import json; s=json.load(open('scene_fix.json')); assert s['cut_fade_ms']==8 and s['shots'][1]['frames']==36, s\""
run "assemble_scene.py with cut_fade_ms + declick" bash -c "cd '$A' && '$PYC' -c \"import json; s=json.load(open('scene_fix.json')); s['declick']=[[0.5,0.6]]; json.dump(s, open('scene_fix2.json','w'))\" && '$PYC' '$T/assemble_scene.py' --config scene_fix2.json --output fixed.mp4 >/dev/null && test -s fixed.mp4"
run "delivery_note.py" bash -c "cd '$W/qa' && '$PYC' '$T/delivery_note.py' --scene good.json --qa good_qa.json --video good.mp4 --out note >/dev/null && grep -q 'Shot map' note.md"
run "run_episode.sh --list / --help" bash -c "bash '$T/run_episode.sh' --list | grep -q autofix && bash '$T/run_episode.sh' --help | grep -q 'progress'"
run "check_locomotion.py passes a grounded runner, fails an air-runner" bash -c "cd '$A' && '$PYC' - <<'PY'
import cv2, numpy as np
W, H = 480, 270
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
# 1. Grounded runner: continuous horizontal floor + stationary planted feet matching ground speed
vw1 = cv2.VideoWriter('loc_good.mp4', fourcc, 24, (W, H))
for f in range(36):
    im = np.full((H, W, 3), (35, 35, 45), np.uint8)
    cv2.rectangle(im, (0, 200), (W, H), (90, 90, 95), -1)
    cv2.line(im, (0, 200), (W, 200), (230, 230, 230), 3)
    # Character body bobbing slightly, feet planted on y=200 matching stationary ground
    cx = 240
    cv2.rectangle(im, (cx - 28, 95), (cx + 28, 200), (40, 90, 180), -1)
    vw1.write(im)
vw1.release()
# 2. Air-runner: no floor at all, pumping legs oscillating rapidly in mid-air
vw2 = cv2.VideoWriter('loc_air.mp4', fourcc, 24, (W, H))
for f in range(36):
    im = np.full((H, W, 3), (30, 35, 50), np.uint8)
    cx = 240
    cv2.rectangle(im, (cx - 24, 60), (cx + 24, 130), (40, 90, 180), -1)
    dx = int(28 * np.sin(f * 0.9))
    cv2.line(im, (cx - 10, 130), (cx - 10 + dx, 180), (200, 180, 160), 10)
    cv2.line(im, (cx + 10, 130), (cx + 10 - dx, 180), (200, 180, 160), 10)
    vw2.write(im)
vw2.release()
PY
'$PYC' '$T/check_locomotion.py' --video loc_good.mp4 --mode run --bbox 0.42,0.34,0.16,0.40 --out loc_g >/dev/null && test -s loc_g_locomotion_sheet.png && ! '$PYC' '$T/check_locomotion.py' --video loc_air.mp4 --mode run --bbox 0.40,0.20,0.20,0.50 --out loc_a >/dev/null && grep -q air_running loc_a.json"
run "check_gaze.py passes mutual eye contact, fails chin/hair miss" bash -c "cd '$A' && '$PYC' - <<'PY'
import cv2, json, numpy as np
W, H = 640, 360
vw = cv2.VideoWriter('gaze_test.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (W, H))
for f in range(36):
    im = np.full((H, W, 3), (30, 25, 40), np.uint8)
    cv2.rectangle(im, (120, 90), (240, 250), (190, 180, 220), -1)
    cv2.rectangle(im, (400, 90), (520, 250), (190, 180, 220), -1)
    vw.write(im)
vw.release()
json.dump({'characters': [
    {'name': 'L', 'face': [120, 90, 120, 160], 'base': [210, 150], 'pupil': [224, 150], 'facing': 1},
    {'name': 'R', 'face': [400, 90, 120, 160], 'base': [430, 150], 'pupil': [416, 150], 'facing': -1}
]}, open('eyes_good.json', 'w'))
json.dump({'characters': [
    {'name': 'L', 'face': [120, 90, 120, 160], 'base': [210, 150], 'pupil': [224, 156], 'facing': 1},
    {'name': 'R', 'face': [400, 90, 120, 160], 'base': [430, 150], 'pupil': [416, 144], 'facing': -1}
]}, open('eyes_bad.json', 'w'))
PY
'$PYC' '$T/check_gaze.py' --video gaze_test.mp4 --mode mutual --eyes eyes_good.json --out gz_g >/dev/null && test -s gz_g_gaze_sheet.png && ! '$PYC' '$T/check_gaze.py' --video gaze_test.mp4 --mode mutual --eyes eyes_bad.json --out gz_b >/dev/null && grep -q looking_at_chin gz_b.json && grep -q looking_at_hair gz_b.json"
run "make_gaze_guide.py renders a visual gaze-guide diagram" bash -c "cd '$A' && '$PYC' '$T/make_gaze_guide.py' --size 640x360 --left 0.35,0.40 --right 0.65,0.40 --out gaze_guide.png >/dev/null && test -s gaze_guide.png"
run "match_ground_speed.py --help and rejects baked-in opaque scene without writing --out" bash -c "cd '$A' && '$PYC' '$T/match_ground_speed.py' --help >/dev/null && '$PYC' - <<'PY'
import cv2, numpy as np
W, H = 320, 180
rng = np.random.default_rng(7)
vw = cv2.VideoWriter('baked_scene.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (W, H))
for f in range(12):
    im = rng.integers(20, 235, (H, W, 3), dtype=np.uint8)
    vw.write(im)
vw.release()
cv2.imwrite('floor_bg.png', np.full((H, W, 3), 120, np.uint8))
PY
rm -f baked_out.mp4 && ! '$PYC' '$T/match_ground_speed.py' --fg baked_scene.mp4 --bg floor_bg.png --out baked_out.mp4 2>mgs.err && grep -q 'WARNING:' mgs.err && test ! -e baked_out.mp4"
rm -rf "$W"
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
