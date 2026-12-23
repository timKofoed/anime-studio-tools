#!/usr/bin/env bash
# Build the anime-studio environments outside any skill folder. No sudo needed.
#   bash setup_envs.sh            core venv + LaMa weight (the anime workflow and all post tools)
#   bash setup_envs.sh --song     also the song-analysis venv (about 2.5 GB more)
#   bash setup_envs.sh --hf       also Node 22 + HyperFrames
set -euo pipefail
R=${ANIME_STUDIO:-/workspace/anime-studio}
T="$R/tools"; E="$R/envs"; M="$R/models"
mkdir -p "$E" "$M"
export PATH="$HOME/bin:$PATH"
bash "$T/get_ffmpeg.sh"
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' 
if [ ! -x "$E/core/bin/python" ]; then
  "$PY" -m venv "$E/core"
  "$E/core/bin/pip" install -q --upgrade pip
  "$E/core/bin/pip" install -q -r "$T/requirements-core.txt"
fi
# sync_check.py needs cv2.CascadeClassifier: OpenCV 5 moved it to the contrib wheel (same version, superset)
if ! "$E/core/bin/python" -c 'import cv2; cv2.CascadeClassifier' 2>/dev/null; then
  "$E/core/bin/pip" uninstall -q -y opencv-python-headless || true
  "$E/core/bin/pip" install -q "$(grep -o '^opencv-contrib-python-headless==[0-9.]*' "$T/requirements-core.txt")"
fi
# anime face cascade for sync_check.py (MIT, nagadomi/lbpcascade_animeface, pinned commit)
if [ ! -s "$M/lbpcascade_animeface.xml" ]; then
  curl -fL --retry 3 -o "$M/lbpcascade_animeface.xml.part" \
    https://raw.githubusercontent.com/nagadomi/lbpcascade_animeface/4433ab1ae1166ea75acfe99eb0f18709dac329a0/lbpcascade_animeface.xml
  mv "$M/lbpcascade_animeface.xml.part" "$M/lbpcascade_animeface.xml"
fi
# mediapipe (Apache-2.0) for check_locomotion.py (Pose Landmarker) and check_gaze.py (Face Landmarker)
if ! "$E/core/bin/python" -c 'import mediapipe' 2>/dev/null; then
  "$E/core/bin/pip" install -q "$(grep -o '^mediapipe==[0-9.]*' "$T/requirements-core.txt")"
fi
if [ ! -s "$M/pose_landmarker_lite.task" ]; then
  curl -fL --retry 3 -o "$M/pose_landmarker_lite.task.part" \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
  mv "$M/pose_landmarker_lite.task.part" "$M/pose_landmarker_lite.task"
fi
if [ ! -s "$M/face_landmarker.task" ]; then
  curl -fL --retry 3 -o "$M/face_landmarker.task.part" \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
  mv "$M/face_landmarker.task.part" "$M/face_landmarker.task"
fi
if [ ! -s "$M/big-lama.pt" ]; then
  curl -fL --retry 3 -o "$M/big-lama.pt.part" \
    https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
  mv "$M/big-lama.pt.part" "$M/big-lama.pt"
fi
for arg in "$@"; do
  case "$arg" in
    --song)
      if [ ! -x "$E/song/bin/python" ]; then
        "$PY" -m venv "$E/song"
        "$E/song/bin/pip" install -q --upgrade pip
        "$E/song/bin/pip" install -q -r "$T/requirements-song.txt" --extra-index-url https://download.pytorch.org/whl/cpu
      fi;;
    --hf) bash "$T/setup_hyperframes.sh";;
  esac
done
echo "envs ready in $E; weights in $M"
