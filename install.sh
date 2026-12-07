#!/usr/bin/env bash
# Install Anime Studio tools. No sudo.
#   bash install.sh              # core venv + LaMa weight + ffmpeg fallback
#   bash install.sh --song --hf  # also song analysis and HyperFrames
#
# Usual case: this checkout IS $ANIME_STUDIO (after
#   git clone --depth 1 --branch v1.1 https://github.com/timKofoed/anime-studio-tools "$ANIME_STUDIO"
# ) and venvs are built in place.
# If ANIME_STUDIO points at another directory, tools/, examples/ and docs/ are copied there first.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
DEST=${ANIME_STUDIO:-$ROOT}
mkdir -p "$DEST"
DEST=$(cd "$DEST" && pwd)
if [ "$DEST" != "$ROOT" ]; then
  mkdir -p "$DEST/tools" "$DEST/examples" "$DEST/docs"
  cp -R "$ROOT/tools/." "$DEST/tools/"
  cp -R "$ROOT/examples/." "$DEST/examples/"
  if [ -d "$ROOT/docs" ]; then cp -R "$ROOT/docs/." "$DEST/docs/"; fi
  if [ ! -e "$DEST/install.sh" ]; then cp "$ROOT/install.sh" "$DEST/install.sh"; fi
fi
export ANIME_STUDIO="$DEST"
export PATH="$HOME/bin:$PATH"
bash "$ANIME_STUDIO/tools/setup_envs.sh" "$@"
echo "installed in $ANIME_STUDIO"
echo "next: bash \"$ANIME_STUDIO/tools/smoke_test.sh\""
