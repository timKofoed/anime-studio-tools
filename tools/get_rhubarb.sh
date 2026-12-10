#!/bin/bash
# Download Rhubarb Lip Sync (MIT, https://github.com/DanielSWolf/rhubarb-lip-sync) into $ANIME_STUDIO/bin/rhubarb-<ver>.
# Usage: tools/get_rhubarb.sh [version]   -> prints the path of the rhubarb binary
set -e
VER=${1:-1.14.0}; ROOT=${ANIME_STUDIO:-$(cd "$(dirname "$0")/.." && pwd)}
case "$(uname -s)" in Darwin) OS=macOS ;; Linux) OS=Linux ;; *) echo "unsupported OS" >&2; exit 1 ;; esac
DIR="$ROOT/bin/Rhubarb-Lip-Sync-$VER-$OS"
if [ ! -x "$DIR/rhubarb" ]; then
  mkdir -p "$ROOT/bin"; TMP=$(mktemp -d)
  curl -fsSL -o "$TMP/r.zip" "https://github.com/DanielSWolf/rhubarb-lip-sync/releases/download/v$VER/Rhubarb-Lip-Sync-$VER-$OS.zip"
  unzip -qo "$TMP/r.zip" -d "$ROOT/bin"; rm -rf "$TMP"
  [ "$OS" = macOS ] && xattr -dr com.apple.quarantine "$DIR" 2>/dev/null || true
fi
"$DIR/rhubarb" --version >&2
echo "$DIR/rhubarb"
