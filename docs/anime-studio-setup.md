# Anime Studio setup (first run, no sudo)

The tools live in the public repo [timKofoed/anime-studio-tools](https://github.com/timKofoed/anime-studio-tools). Install them under one folder, `$ANIME_STUDIO` (default `/workspace/anime-studio`). Full skill references are in `$ANIME_STUDIO/docs/` after the clone.

| Path | What |
|---|---|
| `tools/` | scripts (cut-out, plate, lip-sync, assembly, QA, song analysis, ElevenLabs helpers) |
| `examples/` | example scene, panel, timeline, phone and HyperFrames configs |
| `envs/core` | Python venv: rembg + BiRefNet, CPU torch (LaMa), OpenCV, numpy/scipy, librosa, faster-whisper, requests |
| `envs/song` | optional venv for song analysis (Demucs, stable-ts/Whisper), about 2.5 GB |
| `models/big-lama.pt` | LaMa inpainting weight (206 MB) |
| `node22/`, `hf/` | optional Node 22 + pinned HyperFrames |
| `~/.rembg`, `~/.cache` | model downloads on first use (BiRefNet about 1 GB, Whisper small about 0.5 GB, Demucs and Whisper medium about 2 GB) |

Never write outputs, venvs or downloads inside a skill folder. Projects go in `/workspace/<project>/`. Avoid folder names a box reset may wipe (`build`, `dist`, `out`, `target`, `coverage`, dot-caches); use `renders/`, `work/`, `final/` instead.

Disk: about 4 GB for the core, plus about 4.5 GB with song analysis. CPU only; 8 cores and 15 GB RAM were enough.

## 1. Clone the tools, then install

```bash
export ANIME_STUDIO=${ANIME_STUDIO:-/workspace/anime-studio}
if command -v git >/dev/null; then
  git -c advice.detachedHead=false clone --depth 1 --branch v1.4.1 https://github.com/timKofoed/anime-studio-tools "$ANIME_STUDIO"
else
  tmp=$(mktemp -d)          # unpack in an empty temp dir, so anime-studio-tools-* matches only the tarball's folder
  curl -fsSL https://github.com/timKofoed/anime-studio-tools/archive/refs/tags/v1.4.1.tar.gz | tar -xz -C "$tmp"
  mv "$tmp"/anime-studio-tools-* "$ANIME_STUDIO" && rmdir "$tmp"
fi
bash "$ANIME_STUDIO/install.sh"            # core venv + LaMa + ffmpeg fallback
# bash "$ANIME_STUDIO/install.sh" --song --hf   # add song analysis and HyperFrames when needed
export PATH="$HOME/bin:$PATH"              # if a static ffmpeg was installed into ~/bin
```

Pin the `v1.4.1` tag. If `$ANIME_STUDIO` already has a clone, `git fetch` and check out `v1.4.1` instead of cloning again.

- ffmpeg: the system one is used when it has ffprobe and libx264. Otherwise the installer puts a static GPL-3 build (johnvansickle.com) in `~/bin`. The last resort is the `imageio-ffmpeg` wheel (BSD-2 wrapper around an LGPL/GPL ffmpeg binary), which has no ffprobe. Using ffmpeg as a command-line tool does not put its licence on your videos; do not redistribute the binary.
- Off the box (your own Debian/Ubuntu machine or a Mac), install the system parts first: ffmpeg, python3 with venv, git, curl, DejaVu fonts, and Chrome or Chromium for HyperFrames (Mac: `brew install ffmpeg python git` and the google-chrome cask).
- Torch comes from the PyTorch CPU index. Plain PyPI torch on Linux pulls several GB of CUDA libraries.
- Do not `pip install simple-lama-inpainting`; it fails on Python 3.13. `clean_plate.py` loads the weight with `torch.jit`.

A copy of the scripts is also kept in this skill bundle (`skills/*/scripts/`) as a backup. The bot should install from the public repo above, not by copying those files, unless the clone fails.

If you use ElevenLabs (voices or SFX), review the terms yourself: https://elevenlabs.io/terms-of-use (music: https://elevenlabs.io/music-terms). The API key lives only in env `ELEVENLABS_API_KEY`; never print, log or commit it.

## 2. Smoke test

```bash
bash "$ANIME_STUDIO/tools/smoke_test.sh"
```

It checks ffmpeg and the filters the workflow needs, imports, `--help` on every tool, frame probing, LaMa loading, a BiRefNet cut-out and a LaMa plate on a synthetic panel, faster-whisper loading, and (if installed) the song venv and the HyperFrames CLI. First run downloads the BiRefNet and Whisper models. Every line must say PASS.

## Run tools

`$ANIME_STUDIO/envs/core/bin/python $ANIME_STUDIO/tools/<tool>.py --help`. Song analysis uses `envs/song/bin/python`. Shared helpers such as `mvlib.py` live in `$ANIME_STUDIO/tools` and are on the import path of the other tools.

## Update and drift check

To update a git checkout: `git -C "$ANIME_STUDIO" fetch --tags && git -C "$ANIME_STUDIO" checkout <tag>`, then re-run `install.sh` (it keeps existing envs and only adds what is missing). If `git -C "$ANIME_STUDIO" diff <old> <tag> --stat -- tools/requirements-*.txt` shows changes, also run `$ANIME_STUDIO/envs/core/bin/pip install -r $ANIME_STUDIO/tools/requirements-core.txt` (and `envs/song` with `requirements-song.txt`). Then run the smoke test.

`python3 $ANIME_STUDIO/tools/check_skill_drift.py --fetch-bundle` (or `--bundle "/path/to/grokbots/Comic to Anime Studio"`) checks that the checkout is on a release tag with no local edits, is not behind the latest release, matches the tag pinned here, and equals what the bundle would sync; and that local skills which point at this bundle hold no script copies and reference `$ANIME_STUDIO`. It prints one DRIFT line per problem and exits 1 on drift. `--no-local` skips the local-skill check on a box without pointer skills; `--help` lists everything.

## Public upstreams and licences

- rembg (MIT): https://github.com/danielgatis/rembg · BiRefNet (MIT): https://github.com/ZhengPeng7/BiRefNet
- LaMa (Apache-2.0): https://github.com/advimman/lama · weight: https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt
- faster-whisper (MIT): https://github.com/SYSTRAN/faster-whisper · Whisper weights (MIT)
- Demucs (MIT): https://github.com/facebookresearch/demucs · stable-ts (MIT): https://github.com/jianfch/stable-ts · librosa (ISC)
- OpenCV (Apache-2.0), numpy/scipy/scikit-learn (BSD), Pillow (HPND), PyTorch (BSD-style)
- HyperFrames (Apache-2.0): https://github.com/heygen-com/hyperframes · GSAP standard no-charge licence (commercial use allowed): https://gsap.com/community/standard-license/
- ffmpeg (LGPL/GPL): https://ffmpeg.org/legal.html · static builds: https://johnvansickle.com/ffmpeg/
- ElevenLabs: https://elevenlabs.io/docs · terms https://elevenlabs.io/terms-of-use (music: https://elevenlabs.io/music-terms)
- Tools repo (MIT): https://github.com/timKofoed/anime-studio-tools

## Vision QA models (`$ANIME_STUDIO/models`)
- `mediapipe==1.5.0` (Apache-2.0, CPU-only, pinned in `requirements-core.txt`) + `pose_landmarker_lite.task` (5.6 MB) and `face_landmarker.task` (3.6 MB), downloaded by `setup_envs.sh` / `install.sh`. Used by `check_locomotion.py` (hip/knee/ankle/foot skeleton tracking) and `check_gaze.py` (frontal face/iris landmarks, with anime eyelash/iris fallback for 3/4 profiles).
