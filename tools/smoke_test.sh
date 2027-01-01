#!/usr/bin/env bash
# Quick check that the tools, venvs and weights work. Prints PASS/FAIL per step; exit 1 on any FAIL.
set -uo pipefail
R=${ANIME_STUDIO:-/workspace/anime-studio}; export ANIME_STUDIO="$R"; T=${TOOLS_DIR:-"$R/tools"}; PYC="$R/envs/core/bin/python"
export PATH="$HOME/bin:$PATH"
W=$(mktemp -d); fail=0
ok() { echo "PASS  $1"; }; bad() { echo "FAIL  $1"; fail=1; }
run() { local name=$1; shift; if "$@" >"$W/log" 2>&1; then ok "$name"; else bad "$name"; tail -5 "$W/log"; fi; }

# Environment capabilities not exercised by the offline functional tests below
run "ffmpeg filters (minterpolate, sidechaincompress, loudnorm, ebur128)" bash -c 'f=$(ffmpeg -hide_banner -filters); [[ "$f" == *" drawtext "* ]] || echo "note: no drawtext (static builds); qa_sheet.sh labels off, use sheet_frames.py"; for x in minterpolate sidechaincompress loudnorm ebur128; do [[ "$f" == *" $x "* ]] || { echo missing $x; exit 1; }; done'
run "core imports not covered offline (librosa, requests)" "$PYC" -c 'import librosa, requests'
run "py_compile all tools + --help on non-functionally-tested CLIs" "$PYC" - "$T" <<'PYEOF'
import concurrent.futures, glob, os, py_compile, subprocess, sys
T = sys.argv[1]
libs = {"mvlib.py", "_vq.py", "audiolib.py", "el_api.py", "extract_tools.py", "analyze_song.py", "objpath.py"}
tested = {
    "cutout.py", "clean_plate.py", "key_composite.py", "warp_lipsync.py",
    "key_object.py", "path_guide.py", "composite_object.py", "check_path_motion.py",
    "check_composite.py", "qa_gate.py", "shotlist.py", "build_scene.py",
    "spot_sfx.py", "make_sfx.py", "check_plates.py", "check_refs.py",
    "qa_autofix.py", "assemble_scene.py", "delivery_note.py",
    "check_locomotion.py", "check_gaze.py", "make_gaze_guide.py", "match_ground_speed.py",
    "check_shots.py", "transcribe_check.py",
    "animate_parts.py", "assemble_timeline.py", "audio_sync.py",
    "measure_brightness.py", "split_panels.py",
    "check_matte_leak.py", "track_wobble.py",
}
files = sorted(glob.glob(os.path.join(T, "*.py")))
for f in files:
    py_compile.compile(f, doraise=True)
cli_only = [f for f in files if os.path.basename(f) not in libs and os.path.basename(f) not in tested]
def check_help(path):
    r = subprocess.run([sys.executable, path, "--help"], capture_output=True, text=True)
    return (os.path.basename(path), r.returncode, r.stderr.strip())
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    bad = [x for x in ex.map(check_help, cli_only) if x[1] != 0]
if bad:
    for name, rc, err in bad:
        print(f"--help {name} exited {rc}: {err}", file=sys.stderr)
    sys.exit(1)
PYEOF

# Core library & downloaded model checks
run "mvlib.py: Writer.close() raises on bad encode + flow_dx() finite on blank frames" "$PYC" - "$T" "$W" <<'PYEOF'
import math, sys, numpy as np
sys.path.insert(0, sys.argv[1]); W = sys.argv[2]
from mvlib import Writer, flow_dx
# 1. Odd dimensions fail libx264 yuv420p; Writer.close() must raise RuntimeError
raised = False
try:
    w = Writer(f"{W}/odd.mp4", 63, 63, fps=24)
    try: w.write(np.zeros((63, 63, 3), np.uint8))
    except BrokenPipeError: pass
    w.close()
except RuntimeError:
    raised = True
assert raised, "Writer.close() did not raise RuntimeError on invalid ffmpeg encode"
# 2. Blank / untrackable frames must yield finite 0.0 (never NaN)
blank = [np.zeros((120, 160, 3), np.uint8) for _ in range(4)]
dx, dy = flow_dx(blank)
assert len(dx) == 3 and all(math.isfinite(v) and v == 0.0 for v in dx), dx
assert len(dy) == 3 and all(math.isfinite(v) and v == 0.0 for v in dy), dy
PYEOF
run "anime face cascade (sync_check.py)" "$PYC" -c "import cv2; c=cv2.CascadeClassifier('$R/models/lbpcascade_animeface.xml'); assert not c.empty()"
"$PYC" -c "import cv2,numpy as n; i=n.full((360,480,3),235,n.uint8); cv2.circle(i,(240,190),90,(40,60,200),-1); cv2.rectangle(i,(200,60),(280,110),(30,30,30),-1); cv2.imwrite('$W/panel.png',i)"
run "BiRefNet cut-out (downloads ~1 GB on first run)" "$PYC" "$T/cutout.py" "$W/panel.png" --mask "$W/m.png" --cutout "$W/c.png"
run "cutout.py: soft alpha preserved + --keep-all / --min-area-frac" "$PYC" - "$T" <<'PYEOF'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import cutout
a = np.zeros((64, 64), np.uint8)
a[10:40, 10:40] = 255          # main component (900 px) with soft anti-aliased edge
a[9, 10:40] = 128
a[40, 10:40] = 64
a[48:58, 48:58] = 200          # disconnected accessory (100 px = 11.1% of main)
default = cutout.largest_component(a)
assert default[9, 20] == 128 and default[40, 20] == 64, (int(default[9, 20]), int(default[40, 20]))
assert default[52, 52] == 0, "default should drop smaller disconnected component"
kept_frac = cutout.filter_components(a, min_area_frac=0.1)
assert kept_frac[52, 52] == 200 and kept_frac[9, 20] == 128
kept_all = cutout.filter_components(a, keep_all=True)
assert kept_all[52, 52] == 200 and kept_all[40, 20] == 64
PYEOF
run "LaMa clean plate (default model resolution + feathered seam blend)" bash -c "cd '$W' && ANIME_STUDIO='$R' '$PYC' '$T/clean_plate.py' '$W/panel.png' '$W/m.png' --output '$W/plate.png' >/dev/null && '$PYC' - '$T' <<'PY'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import clean_plate as cp
src = np.zeros((64, 64, 3), np.uint8)
inp = np.full((64, 64, 3), 200, np.uint8)
msk = np.zeros((64, 64), np.uint8); msk[20:44, 20:44] = 255
feathered = cp.blend_plate(src, inp, msk, feather=5)
hard = cp.blend_plate(src, inp, msk, feather=0)
assert feathered[32, 32, 0] == 200 and feathered[2, 2, 0] == 0
edge = feathered[20, 32, 0]
assert 0 < int(edge) < 200, f'expected smooth boundary blend, got {edge}'
assert set(np.unique(hard[:, :, 0]).tolist()) <= {0, 200}
PY"
run "faster-whisper loads (downloads the small model on first run)" "$PYC" -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')"
if [ -x "$R/envs/song/bin/python" ]; then
  run "song venv imports" "$R/envs/song/bin/python" -c 'import demucs, stable_whisper, librosa, torch'
  run "analyze_song.py --help (song venv)" "$R/envs/song/bin/python" "$T/analyze_song.py" --help
fi
[ -x "$R/hf/node_modules/.bin/hyperframes" ] && run "hyperframes CLI" env PATH="$R/node22/bin:$PATH" "$R/hf/node_modules/.bin/hyperframes" --version

# Chroma-key compositing & lip-sync boundary functional tests
run "key_composite.py keys green backdrop onto plate" bash -c "'$PYC' - '$W' <<'PY'
import sys, cv2, numpy as np
W = sys.argv[1]
cv2.imwrite(f'{W}/kc_plate.png', np.full((180, 320, 3), (40, 40, 220), np.uint8))  # red plate (BGR)
vw = cv2.VideoWriter(f'{W}/kc_fg.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (320, 180))
for _ in range(6):
    f = np.full((180, 320, 3), (0, 255, 0), np.uint8)       # flat green backdrop
    f[50:130, 110:210] = (200, 40, 40)                      # blue subject box
    vw.write(f)
vw.release()
PY
'$PYC' '$T/key_composite.py' --plate '$W/kc_plate.png' --i2v '$W/kc_fg.mp4' --output '$W/kc_out.mp4' >/dev/null && '$PYC' - '$W/kc_out.mp4' <<'PY'
import sys, cv2
cap = cv2.VideoCapture(sys.argv[1]); ok, f = cap.read(); cap.release()
assert ok, 'failed to read key_composite output'
bg_b, bg_g, bg_r = [int(x) for x in f[15, 15]]
fg_b, fg_g, fg_r = [int(x) for x in f[90, 160]]
assert bg_r > 180 and bg_g < 80 and bg_b < 80, f'green backdrop did not key out: corner BGR={(bg_b, bg_g, bg_r)}'
assert fg_b > 160 and fg_g < 80 and fg_r < 80, f'subject did not stay opaque: center BGR={(fg_b, fg_g, fg_r)}'
PY"

run "warp_lipsync.py handles t=0.00s phrase start (no ZeroDivisionError)" bash -c "'$PYC' - '$W' <<'PY'
import sys, cv2, numpy as np
W = sys.argv[1]
vw = cv2.VideoWriter(f'{W}/wl_in.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (160, 120))
for i in range(24):
    vw.write(np.full((120, 160, 3), (30 + i * 5, 80, 120), np.uint8))
vw.release()
PY
'$PYC' '$T/warp_lipsync.py' --clip '$W/wl_in.mp4' --clip-spans '0.00-0.40' --line-spans '0.00-0.40' --out '$W/wl_out.mp4' --plan '$W/wl_plan.json' >/dev/null && '$PYC' - '$W/wl_plan.json' <<'PY'
import json, math, sys
p = json.load(open(sys.argv[1]))
assert p['audio_offset'] == 0.0 and p['frames'] > 0 and all(math.isfinite(r) for r in p['rates']), p
PY"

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
run "qa_autofix.py: fixes click + frozen tail and keeps locomotion/gaze in left_for_review" bash -c "cd '$A' && '$PYC' - <<'PY'
import json
qa = {
    'overall': 'fail',
    'checks': {
        'audio_pops': {'status': 'fail', 'items': [{'start_frame': 46, 'end_frame': 46, 'reason': 'audio click at the cut into S2 (step 0.5, 9x the surrounding)', 'severity': 'fail'}]},
        'frozen': {'status': 'review', 'items': [{'start_frame': 80, 'end_frame': 89, 'reason': 'picture frozen for 10 frames', 'severity': 'review'}]},
        'locomotion': {'status': 'fail', 'items': [{'start_frame': 0, 'end_frame': 45, 'reason': 'foot slip 1.4x', 'severity': 'fail'}]},
        'gaze': {'status': 'fail', 'items': [{'start_frame': 10, 'end_frame': 30, 'reason': 'looking_at_chin', 'severity': 'fail'}]},
    },
}
json.dump(qa, open('fq.json', 'w'))
PY
'$PYC' '$T/qa_autofix.py' --scene scene.json --qa fq.json --out scene_fix.json >/dev/null && '$PYC' - <<'PY'
import json
s = json.load(open('scene_fix.json'))
af = json.load(open('scene_fix.json.autofix.json'))
checks = {x['check'] for x in af['left_for_review']}
assert s['cut_fade_ms'] == 8 and s['shots'][1]['frames'] == 36, s
assert {'locomotion', 'gaze'} <= checks, checks
PY"
run "assemble_scene.py with cut_fade_ms + declick" bash -c "cd '$A' && '$PYC' -c \"import json; s=json.load(open('scene_fix.json')); s['declick']=[[0.5,0.6]]; json.dump(s, open('scene_fix2.json','w'))\" && '$PYC' '$T/assemble_scene.py' --config scene_fix2.json --output fixed.mp4 >/dev/null && test -s fixed.mp4"
run "delivery_note.py" bash -c "cd '$W/qa' && '$PYC' '$T/delivery_note.py' --scene good.json --qa good_qa.json --video good.mp4 --out note >/dev/null && grep -q 'Shot map' note.md"
run "run_episode.sh: bash -n, portable timing/jq, --list/--help" bash -c "bash -n '$T/run_episode.sh' && ! grep -q 'date +%s\.%N' '$T/run_episode.sh' && ! grep -q 'eval(' '$T/run_episode.sh' && bash '$T/run_episode.sh' --list | grep -q autofix && bash '$T/run_episode.sh' --help | grep -q 'progress'"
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
run "match_ground_speed.py rejects opaque scene and keys/scrolls solid-green backdrop" bash -c "cd '$A' && '$PYC' - <<'PY'
import cv2, numpy as np
W, H = 320, 180
rng = np.random.default_rng(7)
vw = cv2.VideoWriter('baked_scene.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (W, H))
for _ in range(12):
    vw.write(rng.integers(20, 235, (H, W, 3), dtype=np.uint8))
vw.release()
vw2 = cv2.VideoWriter('green_char.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 24, (W, H))
for _ in range(6):
    im = np.full((H, W, 3), (0, 255, 0), np.uint8)
    im[50:140, 120:200] = (180, 60, 50)
    vw2.write(im)
vw2.release()
bg = np.full((H, W, 3), (60, 60, 140), np.uint8)
for x in range(0, W, 40):
    cv2.line(bg, (x, 0), (x, H), (220, 220, 220), 4)
cv2.imwrite('floor_bg.png', bg)
PY
rm -f baked_out.mp4 && ! '$PYC' '$T/match_ground_speed.py' --fg baked_scene.mp4 --bg floor_bg.png --out baked_out.mp4 2>mgs.err && grep -q 'WARNING:' mgs.err && test ! -e baked_out.mp4 && '$PYC' - '$T' <<'PY'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import match_ground_speed as mgs
frames, w, h, fps, info = mgs.load_foreground_strict('green_char.mp4')
assert len(frames) == 6 and (w, h) == (320, 180) and 'solid-backdrop' in info, info
assert frames[0][10, 10, 3] < 10 and frames[0][95, 160, 3] > 245, (int(frames[0][10, 10, 3]), int(frames[0][95, 160, 3]))
tile = mgs.prepare_tileable_bg('floor_bg.png', 320, 180)
s0 = mgs.sample_scrolled_tile(tile, 0.0, 320)
s1 = mgs.sample_scrolled_tile(tile, 15.0, 320)
assert np.abs(s0.astype(int) - s1.astype(int)).mean() > 5.0, 'background did not scroll'
PY"
run "check_shots.py: <5-shot ref & palette fallback flags drift and passes matching shot" bash -c "cd '$A' && '$PYC' '$T/check_shots.py' --clips calm.mp4 --out cs_cli >/dev/null && '$PYC' - '$T' <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import check_shots as cs
res = [
    {'id': 'S01', 'clip': 'a.mp4', 'items': [], 'metrics': {'frames': 48, 'fps': 24.0, 'palette_max': 0.22, '_dist': [(0, 0.1), (6, 0.22), (12, 0.18)], 'ref': {'M': 0.30}}},
    {'id': 'S02', 'clip': 'b.mp4', 'items': [], 'metrics': {'frames': 48, 'fps': 24.0, 'palette_max': 0.85, '_dist': [(0, 0.1), (6, 0.80), (12, 0.85)], 'ref': {'M': 0.88}}},
]
cs.apply_drift_checks(res, cs.TH, per_second=4)
assert res[0]['items'] == [], f'matching shot should pass: {res[0]["items"]}'
checks = {i['check'] for i in res[1]['items']}
assert checks == {'palette', 'ref'}, f'expected palette+ref drift on <5 shots, got {checks}'
PY"

run "el_api.py: retries HTTP 503 and scrubs API key from errors" "$PYC" - "$T" <<'PYEOF'
import os, sys, types
sys.path.insert(0, sys.argv[1])
os.environ["ELEVENLABS_API_KEY"] = "sk_test_secret_987654321"
import el_api
calls = []
def fake_req(method, url, headers=None, timeout=None, **kw):
    calls.append((method, url, headers.get("xi-api-key")))
    if len(calls) == 1:
        return types.SimpleNamespace(status_code=503, text="service unavailable", headers={})
    return types.SimpleNamespace(status_code=200, text="ok", headers={})
el_api.requests.request = fake_req
el_api.time.sleep = lambda _s: None
r = el_api.call("GET", "/v1/user", retries=3, backoff=0.0)
assert r.status_code == 200 and len(calls) == 2, (r.status_code, len(calls))
assert "sk_test_secret_987654321" not in el_api.scrub("err sk_test_secret_987654321!")
assert "[REDACTED]" in el_api.scrub("err sk_test_secret_987654321!")
try:
    el_api.check(types.SimpleNamespace(status_code=500, text="bad key sk_test_secret_987654321"))
    raise AssertionError("check() should have exited on 500")
except SystemExit as exc:
    msg = str(exc)
    assert "sk_test_secret_987654321" not in msg and "[REDACTED]" in msg, msg
PYEOF

run "transcribe_check.py: Unicode normalise + order/multiplicity-aware coverage" "$PYC" - "$T" <<'PYEOF'
import sys
sys.path.insert(0, sys.argv[1])
import transcribe_check as tc
assert tc.normalise("Hillerød café — don’t stop!") == "hillerød café don't stop", tc.normalise("Hillerød café — don’t stop!")
assert tc.coverage("Hillerød café", "hillerød café") == 1.0
assert tc.coverage("go now", "prev go now next") == 1.0
assert tc.coverage("wait wait wait", "wait") < 0.4, tc.coverage("wait wait wait", "wait")
assert tc.coverage("the cat chased the dog", "dog the chased cat the") < 0.7
PYEOF


run "animate_parts.py: odd dims padded + multi-embers + glow without fire" "$PYC" - "$T" "$W" <<'PYEOF'
import json, subprocess, sys, cv2, numpy as np
T, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, T)
from mvlib import probe, read_frames
# Odd-dimension panel (161x121)
img = np.full((121, 161, 3), 80, np.uint8)
plate = np.full((121, 161, 3), 80, np.uint8)
mask = np.zeros((121, 161), np.uint8); cv2.circle(mask, (80, 60), 25, 255, -1)
cv2.imwrite(f"{W}/ap_img.png", img); cv2.imwrite(f"{W}/ap_plate.png", plate); cv2.imwrite(f"{W}/ap_mask.png", mask)
cfg = {
    "fps": 12, "duration": 1.0, "seed": 5,
    "elements": [
        {"type": "glow", "x_start": 0, "width": 160, "strength": 0.6, "ambient_amp": 0.25, "ambient_cycles": 1},
        {"type": "embers", "count": 25, "x_range": [10, 40], "y_range": [60, 110], "color": [0, 0, 255], "life_period": 1.0},
        {"type": "embers", "count": 25, "x_range": [120, 150], "y_range": [60, 110], "color": [255, 0, 0], "life_period": 1.0},
    ],
}
open(f"{W}/ap_cfg.json", "w").write(json.dumps(cfg))
out = f"{W}/ap_out.mp4"
r = subprocess.run([sys.executable, f"{T}/animate_parts.py", "--config", f"{W}/ap_cfg.json",
                    "--image", f"{W}/ap_img.png", "--plate", f"{W}/ap_plate.png",
                    "--mask", f"{W}/ap_mask.png", "-o", out], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
info = probe(out)
assert info["width"] == 162 and info["height"] == 122 and info["frames"] == 12, info
frs = read_frames(out)
# Glow without fire pulses between frame 0 (sin=0) and frame 3 (sin=1)
assert float(np.mean(frs[3])) > float(np.mean(frs[0])) + 1.0, (np.mean(frs[0]), np.mean(frs[3]))
# Both left (red) and right (blue) ember layers must have independent non-zero motion
left_diff = float(np.mean(np.abs(frs[4][:, :50, 2].astype(float) - frs[0][:, :50, 2].astype(float))))
right_diff = float(np.mean(np.abs(frs[4][:, 110:, 0].astype(float) - frs[0][:, 110:, 0].astype(float))))
assert left_diff > 0.2 and right_diff > 0.2, (left_diff, right_diff)
PYEOF

run "assemble_timeline.py: clean timeline exits 0 + frame MISMATCH exits 1" "$PYC" - "$T" "$W" <<'PYEOF'
import json, subprocess, sys, numpy as np
T, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, T)
from mvlib import Writer
# 24f @ 24fps (1.0s) and 48f @ 48fps (1.0s)
for name, n, fps in (("tl_24.mp4", 24, 24), ("tl_48.mp4", 48, 48)):
    w = Writer(f"{W}/{name}", 160, 120, fps=fps)
    for i in range(n): w.write(np.full((120, 160, 3), (i * 5) % 255, np.uint8))
    w.close()
ok_tl = {"fps": 24, "size": [160, 120], "out": f"{W}/tl_ok.mp4", "segments": [{"label": "a", "src": f"{W}/tl_24.mp4", "frames": 24}]}
open(f"{W}/tl_ok.json", "w").write(json.dumps(ok_tl))
r_ok = subprocess.run([sys.executable, f"{T}/assemble_timeline.py", f"{W}/tl_ok.json", "--report", f"{W}/tl_ok_rep.json"], capture_output=True, text=True)
assert r_ok.returncode == 0 and json.load(open(f"{W}/tl_ok_rep.json"))["ok"] is True, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
# 48f@48fps downsampled to 24fps yields 24 frames, so requesting 40 frames triggers MISMATCH -> exit 1
bad_tl = {"fps": 24, "size": [160, 120], "out": f"{W}/tl_bad.mp4", "segments": [{"label": "b", "src": f"{W}/tl_48.mp4", "frames": 40}]}
open(f"{W}/tl_bad.json", "w").write(json.dumps(bad_tl))
r_bad = subprocess.run([sys.executable, f"{T}/assemble_timeline.py", f"{W}/tl_bad.json", "--report", f"{W}/tl_bad_rep.json"], capture_output=True, text=True)
assert r_bad.returncode == 1 and "MISMATCH" in r_bad.stdout, (r_bad.returncode, r_bad.stdout, r_bad.stderr)
assert json.load(open(f"{W}/tl_bad_rep.json"))["ok"] is False
PYEOF

run "audio_sync.py: t=0 clamp (no negative -ss) + FFT lag recovery" "$PYC" - "$T" "$W" <<'PYEOF'
import re, subprocess, sys, wave, numpy as np
T, W = sys.argv[1], sys.argv[2]
sr = 16000; rng = np.random.default_rng(42)
sig = (rng.standard_normal(sr * 3) * 0.25 * 32767).astype(np.int16)
def write_wav(path, samples):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(samples.tobytes())
write_wav(f"{W}/as_song.wav", sig)
write_wav(f"{W}/as_ok.wav", sig)
# Shift video audio ahead by +25 ms (400 samples): x(t) = song(t + 0.025) => lag = +400 samples (+25.00 ms)
write_wav(f"{W}/as_off.wav", np.concatenate([sig[400:], np.zeros(400, np.int16)]))
r_ok = subprocess.run([sys.executable, f"{T}/audio_sync.py", f"{W}/as_ok.wav", f"{W}/as_song.wav",
                       "--windows", "0.0,0.5", "--len", "0.8", "--max-lag-ms", "200", "--tol-ms", "2.0"],
                      capture_output=True, text=True)
assert r_ok.returncode == 0 and "PASS" in r_ok.stdout, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
r_off = subprocess.run([sys.executable, f"{T}/audio_sync.py", f"{W}/as_off.wav", f"{W}/as_song.wav",
                        "--windows", "0.0", "--len", "0.8", "--max-lag-ms", "200", "--tol-ms", "2.0"],
                       capture_output=True, text=True)
assert r_off.returncode == 1 and "FAIL" in r_off.stdout, (r_off.returncode, r_off.stdout, r_off.stderr)
m = re.search(r"lag ([+-]?\d+) samples", r_off.stdout)
assert m and abs(int(m.group(1)) - 400) <= 2, r_off.stdout
PYEOF

run "measure_brightness.py + split_panels.py: TemporaryDirectory flash check & missing-image guard" "$PYC" - "$T" "$W" <<'PYEOF'
import json, subprocess, sys, cv2, numpy as np
T, W = sys.argv[1], sys.argv[2]
sys.path.insert(0, T)
from mvlib import Writer
# 1. measure_brightness.py on 12-frame clip with a 3-frame flash
w = Writer(f"{W}/mb.mp4", 160, 120, fps=24)
for i in range(12): w.write(np.full((120, 160, 3), 220 if 4 <= i <= 6 else 30, np.uint8))
w.close()
r_mb = subprocess.run([sys.executable, f"{T}/measure_brightness.py", f"{W}/mb.mp4", "--json"], capture_output=True, text=True)
assert r_mb.returncode == 0, r_mb.stderr
d = json.loads(r_mb.stdout)
assert d["frames"] == 12 and len(d["flashes"]) == 1, d
# 2. split_panels.py on synthetic 2-panel page + missing image guard
page = np.full((220, 300, 3), 255, np.uint8)
page[10:100, 10:290] = (50, 80, 120); page[120:210, 10:290] = (120, 80, 50)
cv2.imwrite(f"{W}/sp_page.png", page)
r_sp = subprocess.run([sys.executable, f"{T}/split_panels.py", f"{W}/sp_page.png", "--outdir", f"{W}/sp_out"], capture_output=True, text=True)
assert r_sp.returncode == 0 and len(json.load(open(f"{W}/sp_out/panels.json"))["panels"]) == 2, (r_sp.returncode, r_sp.stdout, r_sp.stderr)
r_bad = subprocess.run([sys.executable, f"{T}/split_panels.py", f"{W}/does_not_exist.png", "--outdir", f"{W}/sp_out"], capture_output=True, text=True)
assert r_bad.returncode != 0 and "could not read image" in r_bad.stderr, (r_bad.returncode, r_bad.stderr)
PYEOF

run "MediaPipe Pose & Face real .task model initialization and inference" "$PYC" - "$T" <<'PYEOF'
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import check_locomotion as cl, check_gaze as cg
mp_p, pose_det = cl.load_pose_landmarker()
assert mp_p is not None and pose_det is not None, "pose_landmarker_lite.task failed to load"
frame = np.full((240, 320, 3), 180, np.uint8)
kp = cl.detect_pose_keypoints(frame, mp_p, pose_det, 320, 240)
assert kp is None or isinstance(kp, dict), type(kp)
pose_det.close()
mp_f, face_det = cg.load_face_landmarker()
assert mp_f is not None and face_det is not None, "face_landmarker.task failed to load"
faces = cg.detect_mp_faces(frame, mp_f, face_det, "camera")
assert isinstance(faces, list), type(faces)
face_det.close()
PYEOF


run "key_composite.py: post-blur alpha crunch + exact plate pass-through outside the silhouette" "$PYC" - "$T" "$W" <<'PYEOF'
import subprocess, sys, cv2, numpy as np
T, W = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(5)
H, Wd = 240, 400
plate = np.clip(np.full((H, Wd, 3), (30, 22, 18), np.float32) + rng.normal(0, 1.5, (H, Wd, 3)), 0, 255).astype(np.uint8)
cv2.imwrite(f"{W}/kcx_plate.png", plate)
vw = cv2.VideoWriter(f"{W}/kcx_green.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 24, (320, 240))
for _ in range(4):
    f = np.full((240, 320, 3), (25, 215, 25), np.float32)
    cv2.circle(f, (160, 120), 45, (30, 25, 25), -1, lineType=cv2.LINE_AA)
    vw.write(np.clip(f, 0, 255).astype(np.uint8))
vw.release()
# keyed layer occupies x=40..360 only, so a residual-alpha tint would show as a rectangle there
for floor, tag in (("0.015", "crunch"), ("0", "nofloor")):
    r = subprocess.run([sys.executable, f"{T}/key_composite.py", "--plate", f"{W}/kcx_plate.png", "--i2v", f"{W}/kcx_green.mp4",
                        "-o", f"{W}/kcx_{tag}.mp4", "--x", "40", "--width", "320", "--alpha-floor", floor,
                        "--frames-dir", f"{W}/kcx_{tag}"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
c = cv2.imread(f"{W}/kcx_crunch/f0000.png").astype(int)
d = np.abs(c - plate.astype(int)).max(axis=2)
ys, xs = np.where(d > 0)
assert len(xs) > 0, "nothing composited"
# the silhouette is the dark circle around (200,120) radius ~45 in plate coords; changes must stay near it
assert xs.min() >= 140 and xs.max() <= 260 and ys.min() >= 60 and ys.max() <= 180, (xs.min(), xs.max(), ys.min(), ys.max())
# outside the keyed layer and in the layer background: bit-exact plate
assert d[:, :40].max() == 0 and d[:, 360:].max() == 0
bg = np.ones((H, Wd), bool); bg[60:180, 140:260] = False
assert d[bg].max() == 0, d[bg].max()
# the subject itself is still composited
assert d[120, 200] > 3, d[120, 200]
# rounding, not truncation: to_u8 rounds
sys.path.insert(0, T)
import key_composite as kc
assert kc.to_u8(np.array([[10.6, 10.4]], np.float32)).tolist() == [[11, 10]]
a = kc.crunch_alpha(np.array([[0.0, 0.01, 0.07, 1.0]], np.float32), 0.015)
assert a[0, 0] == 0 and a[0, 1] == 0 and 0 < a[0, 2] < 0.07 and a[0, 3] == 1.0, a
PYEOF

run "check_matte_leak.py: clean composite PASS, subtle dark box leak FAIL, JSON + exit codes" "$PYC" - "$T" "$W" <<'PYEOF'
import json, os, subprocess, sys, cv2, numpy as np
T, W = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(1)
for sub in ("ml_plate", "ml_clean", "ml_leak"):
    os.makedirs(f"{W}/{sub}", exist_ok=True)
for i in range(6):
    p = np.clip(np.full((240, 400, 3), (30, 22, 18), np.float32) + rng.normal(0, 2, (240, 400, 3)), 0, 255).astype(np.uint8)
    c = p.copy(); cv2.circle(c, (200, 120), 40, (60, 60, 200), -1, lineType=cv2.LINE_AA)
    l = c.astype(np.int16); l[50:190, 120:280] -= 3  # subtle dark rectangular box around the element
    cv2.imwrite(f"{W}/ml_plate/f{i:04d}.png", p)
    cv2.imwrite(f"{W}/ml_clean/f{i:04d}.png", c)
    cv2.imwrite(f"{W}/ml_leak/f{i:04d}.png", np.clip(l, 0, 255).astype(np.uint8))
def run(*a):
    return subprocess.run([sys.executable, f"{T}/check_matte_leak.py", *a], capture_output=True, text=True)
ok = run("--comp", f"{W}/ml_clean", "--plate", f"{W}/ml_plate", "--json", f"{W}/ml_ok.json", "--diff-sheet", f"{W}/ml_ok.png")
assert ok.returncode == 0, (ok.returncode, ok.stdout, ok.stderr)
j = json.load(open(f"{W}/ml_ok.json"))
assert j["result"] == "PASS" and len(j["frames_checked"]) == 6 and os.path.getsize(f"{W}/ml_ok.png") > 0, j
bad = run("--comp", f"{W}/ml_leak", "--plate", f"{W}/ml_plate", "--frames", "1,4", "--json", f"{W}/ml_bad.json")
assert bad.returncode == 1, (bad.returncode, bad.stdout, bad.stderr)
jb = json.load(open(f"{W}/ml_bad.json"))
assert jb["result"] == "FAIL" and [f["frame"] for f in jb["failing"]] == [1, 4], jb
assert all("rectangular box" in " ".join(f["reasons"]) for f in jb["failing"]), jb["failing"]
assert "failing frames: [1, 4]" in bad.stdout, bad.stdout
# a solid rectangular object is content, not a leak
r = cv2.imread(f"{W}/ml_plate/f0000.png"); rr = r.copy(); rr[60:180, 100:300] = (60, 60, 200)
os.makedirs(f"{W}/ml_rect", exist_ok=True); cv2.imwrite(f"{W}/ml_rect/f0000.png", rr)
rect = run("--comp", f"{W}/ml_rect", "--plate", f"{W}/ml_plate")
assert rect.returncode == 0, (rect.returncode, rect.stdout)
PYEOF

run "track_wobble.py: recovers synthetic wobble (<0.3 px) + --verify-lockstep PASS/FAIL" "$PYC" - "$T" "$W" <<'PYEOF'
import json, subprocess, sys, cv2, numpy as np
T, W = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(7)
H, Wd, N, fps = 360, 640, 90, 30
world = cv2.GaussianBlur(rng.integers(0, 255, (H + 200, Wd + 200, 3)).astype(np.uint8), (0, 0), 2.0)
for _ in range(250):
    cv2.circle(world, (int(rng.integers(0, Wd + 200)), int(rng.integers(0, H + 200))), int(rng.integers(3, 14)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
t = np.arange(N) / fps
sx = 3.0 * np.sin(2 * np.pi * 1.9 * t) + 0.8 * np.sin(2 * np.pi * 3.7 * t + 1)
sy = 6.0 * np.sin(2 * np.pi * 1.9 * t + 0.4) + 1.5 * np.sin(2 * np.pi * 3.8 * t)
vw = cv2.VideoWriter(f"{W}/tw.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (Wd, H))
for i in range(N):
    vw.write(cv2.warpAffine(world, np.float32([[1, 0, 100 - sx[i]], [0, 1, 100 - sy[i]]]), (Wd, H), flags=cv2.INTER_LINEAR))
vw.release()
r = subprocess.run([sys.executable, f"{T}/track_wobble.py", f"{W}/tw.mp4", "--out", f"{W}/tw.json", "--plot", f"{W}/tw.png"], capture_output=True, text=True)
assert r.returncode == 0, (r.stdout, r.stderr)
tr = json.load(open(f"{W}/tw.json"))
cx, cy = np.array(tr["cum_dx"]), np.array(tr["cum_dy"])
# content shift sign: compare with the sign that matches; magnitude must be sub-pixel
ex = min(np.sqrt(np.mean((cx - (sx - sx[0])) ** 2)), np.sqrt(np.mean((cx + (sx - sx[0])) ** 2)))
ey = min(np.sqrt(np.mean((cy - (sy - sy[0])) ** 2)), np.sqrt(np.mean((cy + (sy - sy[0])) ** 2)))
assert ex < 0.3 and ey < 0.3, (ex, ey)
assert abs(np.corrcoef(cx, sx)[0, 1]) > 0.98 and abs(np.corrcoef(cy, sy)[0, 1]) > 0.98
assert len(tr["bob_dy"]) == N and tr["stats"]["median_inliers"] > 50
wx = 100 + 6.0 * t; wy = 80 + 9.0 * t
def dump(name, fx, fy):
    json.dump([{"frame": i, "px": float(fx(i)), "py": float(fy(i)), "wx": float(wx[i]), "wy": float(wy[i])} for i in range(N)], open(f"{W}/{name}", "w"))
dump("tw_lock.json", lambda i: wx[i] + cx[i], lambda i: wy[i] + cy[i])
dump("tw_stuck.json", lambda i: wx[i], lambda i: wy[i])
def verify(name):
    return subprocess.run([sys.executable, f"{T}/track_wobble.py", "--track", f"{W}/tw.json", "--verify-lockstep", f"{W}/{name}", "--json", f"{W}/{name}.rep"], capture_output=True, text=True)
ok = verify("tw_lock.json")
assert ok.returncode == 0, (ok.returncode, ok.stdout, ok.stderr)
rep = json.load(open(f"{W}/tw_lock.json.rep"))
assert rep["result"] == "PASS" and rep["r_dx"] > 0.98 and rep["r_dy"] > 0.98, rep
bad = verify("tw_stuck.json")
assert bad.returncode == 1 and json.load(open(f"{W}/tw_stuck.json.rep"))["result"] == "FAIL", (bad.returncode, bad.stdout)
PYEOF

# Code-rendered shots: beats -> cues, deterministic low-res render (twice, must be identical),
# cue-synced composite, QA checker PASS on the good output and FAIL with the exact broken frames.
if command -v node >/dev/null 2>&1 && { command -v google-chrome-stable >/dev/null 2>&1 || command -v google-chrome >/dev/null 2>&1 || command -v chromium >/dev/null 2>&1 || [ -n "${CHROME_BIN:-}" ]; }; then
run "code-rendered shots: beats_to_cues + render_code_frames (deterministic) + cue_relight_composite + check_code_render PASS/FAIL" "$PYC" - "$T" "$W" "$T/../examples" <<'PYEOF'
import hashlib, json, os, subprocess, sys
import numpy as np
from PIL import Image
T, W, EX = sys.argv[1:4]
D = os.path.join(W, "code"); os.makedirs(D, exist_ok=True)
ana = {"beats": [0.5, 1.0, 1.5, 2.0, 2.5], "bars": [0.5, 2.5]}
json.dump(ana, open(f"{D}/analysis.json", "w"))
cues_p = f"{D}/cues.json"
r = subprocess.run([sys.executable, f"{T}/beats_to_cues.py", f"{D}/analysis.json", "-o", cues_p, "--duration", "3",
                    "--fps", "30", "--at", "1.0,2.0", "--width", "320", "--height", "180", "--set", "1:double=1"],
                   capture_output=True, text=True)
assert r.returncode == 0, r.stderr
cues = json.load(open(cues_p))
assert cues["num_frames"] == 90 and [e["peak_frame"] for e in cues["events"]] == [30, 60], cues
assert cues["events"][1].get("restrike_offset_frames") == 4, cues["events"][1]
page = f"{EX}/storm_scene.html"
assert os.path.exists(page), page
def render(out, extra):
    r = subprocess.run(["node", f"{T}/render_code_frames.mjs", "--page", page, "--cues", cues_p, "--out", out] + extra,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
render(f"{D}/a", ["--workers", "2"])
render(f"{D}/b", ["--frames", ",".join(str(i) for i in range(90))])
hs = lambda d: [hashlib.md5(open(f"{d}/f{i:04d}.png", "rb").read()).hexdigest() for i in range(90)]
assert len([f for f in os.listdir(f"{D}/a") if f.endswith(".png")]) == 90
assert hs(f"{D}/a") == hs(f"{D}/b"), "renders are not deterministic / differ between worker counts"
assert Image.open(f"{D}/a/f0000.png").size == (320, 180)
# character cut-out: opaque blob with a red glow
ch = np.zeros((120, 60, 4), np.uint8)
ch[10:120, 10:50] = (60, 60, 80, 255)
ch[20:26, 24:36] = (240, 40, 40, 255)
Image.fromarray(ch).save(f"{D}/char.png")
r = subprocess.run([sys.executable, f"{T}/cue_relight_composite.py", "--bg", f"{D}/a", "--cues", cues_p, "--cutout", f"{D}/char.png",
                    "--out", f"{D}/comp", "--height", "150", "--workers", "2"], capture_output=True, text=True)
assert r.returncode == 0, r.stdout + r.stderr
chk = lambda *a: subprocess.run([sys.executable, f"{T}/check_code_render.py", *a], capture_output=True, text=True)
ok = chk("--frames", f"{D}/comp", "--cues", cues_p, "--background", f"{D}/a")
assert ok.returncode == 0, ok.stdout + ok.stderr
os.makedirs(f"{D}/bad", exist_ok=True)
for i in range(90):
    if i == 10: continue
    im = np.array(Image.open(f"{D}/comp/f{i:04d}.png")).astype(int)
    if i == 85: im = np.clip(im + 40, 0, 255)
    Image.fromarray(im.astype(np.uint8)).save(f"{D}/bad/f{i:04d}.png")
bad = chk("--frames", f"{D}/bad", "--cues", cues_p)
assert bad.returncode == 1, bad.stdout
assert "frames [10]" in bad.stdout and "frames [85" in bad.stdout, bad.stdout
PYEOF
else
  echo "SKIP  code-rendered shots (node or Chrome not found)"
fi

rm -rf "$W"
[ $fail = 0 ] && echo "ALL PASS" || { echo "SOME FAILED"; exit 1; }
