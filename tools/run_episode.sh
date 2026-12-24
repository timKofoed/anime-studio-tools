#!/usr/bin/env bash
# run_episode.sh: run every scripted step of an episode (or a section) from its shotlist.json, with progress + resume.
#
#   run_episode.sh <project dir> [--name cut] [--from STEP] [--only STEP] [--force] [--list] [--dry-run]
#
# The project dir holds shotlist.json (see shotlist.py / docs/recipes/automation.md); outputs go to work/, ls/, renders/.
# Steps (in order; each writes work/stamps/<step>.done when it succeeds, and a re-run skips stamped steps):
#   validate   shotlist.py validate                  -> work/validate.json            (errors stop the run)
#   refs       check_refs.py                         -> work/check_refs.json          (fail stops; review goes on)
#   prompts    shotlist.py prompts                   -> work/prompts.json/.md         (for the video model)
#   clips      every shot clip exists                -> stops and lists the missing clips (generate them from prompts.md)
#   shots      check_shots.py                        -> work/check_shots.json         (fail stops: regenerate those clips)
#   tts        tts_batch.py (missing lines only)     -> lines/*.wav, takes/tts_batch.json (ElevenLabs credits)
#   lipsync    auto_lipsync.py                       -> ls/<id>.mp4 + plans
#   scene0     build_scene.py --no-sfx               -> scene_nosfx.json + work/bed.wav
#   rough      assemble_scene.py                     -> renders/<name>_nosfx.mp4
#   spot       spot_sfx.py propose (only when the shotlist's sfx.cues file is missing) -> stops: write the prompts
#   sfx        make_sfx.py gen + stem (ducked by sfx.duck_db under the voices)       -> work/sfx_stem.wav
#   scene      build_scene.py                        -> scene.json
#   cut        assemble_scene.py --qa                -> renders/<name>.mp4 + renders/<name>_qa.json
#   autofix    qa_autofix.py --assemble (when the gate did not pass) -> scene_fixed.json, renders/<name>_fixed.mp4
#   note       delivery_note.py                      -> renders/<name>_delivery.md
# Progress: work/progress.json ({step: {status, rc, seconds}}) and one line per step on stdout.
# --from STEP clears the stamps from STEP on; --only STEP runs one step; --force ignores all stamps.
# Tools run with $PYTHON (default python3; use the env that has numpy/opencv/faster-whisper).
# Exit: 0 all done and the gate passed, 2 done with review items, 1 a step failed, 3 stopped for a person (clips, spot).
set -uo pipefail
usage() { sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'; }
[ $# -ge 1 ] || { usage; exit 1; }
case "$1" in -h|--help) usage; exit 0;; --list) echo validate refs prompts clips shots tts lipsync scene0 rough spot sfx scene cut autofix note | tr ' ' '\n'; exit 0;; esac
P=$(cd "$1" && pwd) || exit 1; shift
NAME=cut FROM= ONLY= FORCE=0 LIST=0 DRY=0
while [ $# -gt 0 ]; do case "$1" in
  --name) NAME=$2; shift;; --from) FROM=$2; shift;; --only) ONLY=$2; shift;; --force) FORCE=1;; --list) LIST=1;; --dry-run) DRY=1;;
  -h|--help) usage; exit 0;; *) echo "unknown option $1" >&2; exit 1;; esac; shift; done
STEPS=(validate refs prompts clips shots tts lipsync scene0 rough spot sfx scene cut autofix note)
if [ $LIST = 1 ]; then printf '%s\n' "${STEPS[@]}"; exit 0; fi
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "${PYTHON:-}" ]; then
  PY=$PYTHON
elif [ -n "${ANIME_STUDIO:-}" ] && [ -x "$ANIME_STUDIO/envs/core/bin/python" ]; then
  PY="$ANIME_STUDIO/envs/core/bin/python"
elif [ -x "$HERE/../envs/core/bin/python" ]; then
  PY="$HERE/../envs/core/bin/python"
else
  PY=python3
fi
tool() { for d in "$HERE" "$HERE/../../anime-studio-shot-qa/scripts" "$HERE/../../anime-studio-comic-page-to-anime-scene/scripts"; do
           [ -f "$d/$1" ] && { echo "$d/$1"; return; }; done; echo "missing tool $1" >&2; exit 1; }
SL="$P/shotlist.json"; [ -f "$SL" ] || { echo "no $SL" >&2; exit 1; }
cd "$P"; mkdir -p work/stamps ls renders
if [ -n "$FROM" ]; then on=0; for s in "${STEPS[@]}"; do [ "$s" = "$FROM" ] && on=1; [ $on = 1 ] && rm -f "work/stamps/$s.done"; done; fi
prog() { "$PY" - "$@" <<'PYEOF'
import json, os, sys, time
p = "work/progress.json"; d = json.load(open(p)) if os.path.isfile(p) else {}
step, status, rc, secs = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
d[step] = {"status": status, "rc": rc, "seconds": round(secs, 1), "at": time.strftime("%Y-%m-%d %H:%M:%S")}
json.dump(d, open(p, "w"), indent=1)
PYEOF
}
jq_() { "$PY" -c 'import json, sys
d = json.load(open(sys.argv[1]))
cur = d
for k in sys.argv[2].split("."):
    cur = cur.get(k) if isinstance(cur, dict) else None
v = sys.argv[3] if cur is None and len(sys.argv) > 3 else cur
print("" if v is None else v)' "$SL" "$1" "${2-}"; }
CUES=$(jq_ "sfx.cues"); DUCK=$(jq_ "sfx.duck_db" 0)
FINAL=renders/$NAME.mp4; WORST=0
run_step() {
  case $1 in
    validate) "$PY" "$(tool shotlist.py)" validate "$SL" --out work/validate.json ;;
    refs)     "$PY" "$(tool check_refs.py)" --shotlist "$SL" --out work/check_refs ;;
    prompts)  "$PY" "$(tool shotlist.py)" prompts "$SL" --out work/prompts.json --md work/prompts.md ;;
    clips)    "$PY" - "$SL" <<'PYEOF'
import json, os, sys
d = json.load(open(sys.argv[1])); root = os.path.dirname(os.path.abspath(sys.argv[1]))
miss = [s["id"] + ": " + s["clip"] for s in d["shots"] if not os.path.isfile(os.path.join(root, s["clip"]))]
for m in miss: print("missing clip", m)
sys.exit(3 if miss else 0)
PYEOF
    ;;
    shots)    "$PY" "$(tool check_shots.py)" --shotlist "$SL" --out work/check_shots ;;
    tts)      "$PY" "$(tool tts_batch.py)" --shotlist "$SL" --takes takes ;;
    lipsync)  AV=; [ -n "$CUES" ] && [ -f "$CUES" ] && AV=$CUES
              "$PY" "$(tool auto_lipsync.py)" --shotlist "$SL" --outdir ls ${AV:+--avoid-cues "$AV"} ;;
    scene0)   "$PY" "$(tool build_scene.py)" --shotlist "$SL" --lipsync ls --out scene_nosfx.json --bed work/bed.wav --no-sfx ;;
    rough)    "$PY" "$(tool assemble_scene.py)" --config scene_nosfx.json --output "renders/${NAME}_nosfx.mp4" ;;
    spot)     if [ -z "$CUES" ]; then echo "no sfx.cues in the shotlist: skipping SFX"; return 0; fi
              if [ -f "$CUES" ]; then echo "cue sheet $CUES exists"; return 0; fi
              mkdir -p "$(dirname "$CUES")"
              "$PY" "$(tool spot_sfx.py)" propose --scene scene_nosfx.json --video "renders/${NAME}_nosfx.mp4" --out "${CUES%.json}_proposed.json" --sheets work/spot_sheets || return 1
              echo "PERSON: review ${CUES%.json}_proposed.json (strips in work/spot_sheets), write each kept cue's prompt, save it as $CUES, then re-run"; return 3 ;;
    sfx)      if [ -z "$CUES" ]; then return 0; fi
              "$PY" "$(tool make_sfx.py)" gen --cues "$CUES" || return 1
              "$PY" "$(tool make_sfx.py)" stem --cues "$CUES" --out work/sfx_stem.wav --scene scene_nosfx.json --duck-db "$DUCK" ;;
    scene)    "$PY" "$(tool build_scene.py)" --shotlist "$SL" --lipsync ls --out scene.json --bed work/bed.wav --sfx-stem work/sfx_stem.wav ;;
    cut)      "$PY" "$(tool assemble_scene.py)" --config scene.json --output "$FINAL" --qa; r=$?
              # a gate FAIL (rc 1 with a fresh report) goes on to autofix; a render error stops
              if [ $r = 1 ] && [ -f "renders/${NAME}_qa.json" ] && [ "renders/${NAME}_qa.json" -nt scene.json ]; then return 2; fi; return $r ;;
    autofix)  if "$PY" -c "import json,sys; sys.exit(0 if json.load(open('renders/${NAME}_qa.json'))['overall']=='pass' else 1)"; then echo "gate passed: nothing to fix"; return 0; fi
              "$PY" "$(tool qa_autofix.py)" --scene scene.json --qa "renders/${NAME}_qa.json" --out scene_fixed.json --assemble "renders/${NAME}_fixed.mp4"; r=$?
              [ $r = 3 ] && { echo "nothing auto-fixable; the open items are for a person"; return 2; }
              [ $r = 1 ] && [ -f "renders/${NAME}_fixed_qa.json" ] && { echo "fixed cut still has failing items (see the delivery note)"; return 2; }; return $r ;;
    note)     V=$FINAL; Q=renders/${NAME}_qa.json; S=scene.json; A=
              if [ -f "renders/${NAME}_fixed.mp4" ] && [ -f "renders/${NAME}_fixed_qa.json" ] && [ -f scene_fixed.json.autofix.json ] \
                 && [ "renders/${NAME}_fixed.mp4" -nt "$FINAL" ]; then V=renders/${NAME}_fixed.mp4; Q=renders/${NAME}_fixed_qa.json; S=scene_fixed.json; A=scene_fixed.json.autofix.json; fi
              "$PY" "$(tool delivery_note.py)" --scene "$S" --qa "$Q" --video "$V" --out "renders/${NAME}_delivery" --shotlist "$SL" \
                 ${A:+--autofix "$A"} --credits 'takes/*.jsonl' --check-shots work/check_shots.json --check-refs work/check_refs.json ;;
  esac
}
for s in "${STEPS[@]}"; do
  [ -n "$ONLY" ] && [ "$s" != "$ONLY" ] && continue
  if [ $FORCE = 0 ] && [ -z "$ONLY" ] && [ -f "work/stamps/$s.done" ]; then echo "[skip] $s (done; --from $s to redo)"; continue; fi
  if [ $DRY = 1 ]; then echo "[would run] $s"; continue; fi
  echo "[run ] $s"; t0=$("$PY" -c "import time; print(time.time())"); run_step "$s" > "work/$s.log" 2>&1; rc=$?; t1=$("$PY" -c "import time; print(time.time())")
  secs=$("$PY" -c "import sys; print(float(sys.argv[2])-float(sys.argv[1]))" "$t0" "$t1"); tail -n 4 "work/$s.log" | sed 's/^/       /'
  case $rc in
    0) prog "$s" done 0 "$secs"; touch "work/stamps/$s.done"; echo "[ ok ] $s (${secs%.*} s)";;
    2) prog "$s" review 2 "$secs"; touch "work/stamps/$s.done"; WORST=2; echo "[rvw ] $s: review items (see work/$s.log)";;
    3) prog "$s" stopped 3 "$secs"; echo "[stop] $s: needs a person (see work/$s.log)"; exit 3;;
    *) prog "$s" failed "$rc" "$secs"; echo "[FAIL] $s (rc $rc; see work/$s.log)"; exit 1;;
  esac
done
exit $WORST
