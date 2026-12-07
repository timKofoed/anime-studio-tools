#!/usr/bin/env bash
# qa_sheet.sh in.mp4 out.png [step] -> every Nth frame, 6 columns, labelled with the SOURCE frame number.
# Labels need ffmpeg's drawtext filter; some static builds lack it, then the sheet is unlabelled
# (use sheet_frames.py for labelled sheets drawn with Pillow instead).
set -euo pipefail
s=${3:-8}
lab=""
if [[ "$(ffmpeg -hide_banner -filters 2>/dev/null)" == *" drawtext "* ]]; then
  lab=",drawtext=text='%{eif\:n*$s\:d}':x=4:y=4:fontcolor=yellow:fontsize=14:box=1:boxcolor=black@0.5"
else
  echo "qa_sheet: ffmpeg has no drawtext, sheet is unlabelled (frame = tile index x $s)" >&2
fi
ffmpeg -v error -y -i "$1" -vf "select='not(mod(n\,$s))',scale=320:-2${lab},tile=6x6" -frames:v 1 "$2"
