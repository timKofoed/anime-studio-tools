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
