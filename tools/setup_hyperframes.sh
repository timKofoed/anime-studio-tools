#!/usr/bin/env bash
# Node 22 + pinned HyperFrames 0.8.185 and GSAP 3.15.0, all under $ANIME_STUDIO (no sudo, no global npm).
# Rendering also needs a Chrome or Chromium; HyperFrames looks for one, see `hyperframes doctor`.
set -euo pipefail
R=${ANIME_STUDIO:-/workspace/anime-studio}
NODE_VER=22.23.4
mkdir -p "$R/hf"
if [ ! -x "$R/node22/bin/node" ]; then
  case "$(uname -m)" in x86_64) A=x64;; aarch64|arm64) A=arm64;; *) echo "unsupported arch"; exit 1;; esac
  OS=$(uname -s | tr A-Z a-z)
  curl -fsSL "https://nodejs.org/dist/v$NODE_VER/node-v$NODE_VER-$OS-$A.tar.xz" -o "$R/node.tar.xz"
  python3 -c 'import sys,tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2])' "$R/node.tar.xz" "$R" && ln -sfn "$R/node-v$NODE_VER-$OS-$A" "$R/node22" && rm "$R/node.tar.xz"
fi
export PATH="$R/node22/bin:$PATH"
cd "$R/hf"
cat > package.json <<'J'
{ "name": "anime-studio-hf", "private": true, "version": "1.0.0",
  "dependencies": { "hyperframes": "0.8.185", "gsap": "3.15.0" } }
J
npm install --no-audit --no-fund --save-exact
./node_modules/.bin/hyperframes telemetry disable || true
./node_modules/.bin/hyperframes --version
