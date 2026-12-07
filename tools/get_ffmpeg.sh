#!/usr/bin/env bash
# Make sure ffmpeg AND ffprobe (with libx264) are on PATH without sudo.
# 1) system ffmpeg if present; 2) a static Linux build into ~/bin (GPL-3 build, used as a CLI tool only);
# 3) last resort: the imageio-ffmpeg wheel's ffmpeg binary (no ffprobe, so probe-based scripts fail).
set -euo pipefail
BIN=${FFMPEG_BIN_DIR:-$HOME/bin}
have() { command -v "$1" >/dev/null 2>&1; }
if have ffmpeg && have ffprobe && [[ "$(ffmpeg -hide_banner -encoders 2>/dev/null)" == *libx264* ]]; then
  echo "ffmpeg ok: $(command -v ffmpeg)"; exit 0
fi
mkdir -p "$BIN"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) A=amd64;; Linux-aarch64) A=arm64;; *) A="";;
esac
if [ -n "$A" ]; then
  T=$(mktemp -d)
  if curl -fsSL "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-$A-static.tar.xz" -o "$T/ff.tar.xz"; then
    # python's tarfile handles .xz even where the xz binary is missing
    python3 -c 'import sys,tarfile; tarfile.open(sys.argv[1]).extractall(sys.argv[2])' "$T/ff.tar.xz" "$T"
    cp "$T"/ffmpeg-*-static/ffmpeg "$T"/ffmpeg-*-static/ffprobe "$BIN/"
    rm -rf "$T"
    echo "installed static ffmpeg + ffprobe into $BIN (add it to PATH: export PATH=$BIN:\$PATH)"
    exit 0
  fi
  rm -rf "$T"
fi
echo "static build not available; falling back to imageio-ffmpeg (ffmpeg only, NO ffprobe)" >&2
python3 -m venv "$BIN/.imageio-ffmpeg" && "$BIN/.imageio-ffmpeg/bin/pip" -q install imageio-ffmpeg==0.6.0
ln -sf "$("$BIN/.imageio-ffmpeg/bin/python" -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" "$BIN/ffmpeg"
echo "linked $BIN/ffmpeg; ffprobe is still missing" >&2
