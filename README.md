# Anime Studio tools

Local CPU tools used by the **Comic to Anime Studio** Grok Bot: character cut-outs and clean plates, panel animation, re-voicing and lip-sync, scene and timeline assembly, shot QA, song analysis, and HyperFrames helpers.

The bot's skills (install, workflow, prompting) live with the Comic to Anime Studio template. This repository is the installable tool set those skills call, under `$ANIME_STUDIO`. Full skill references are in `docs/` (one file per skill).

## Install (no sudo)

```bash
export ANIME_STUDIO=${ANIME_STUDIO:-/workspace/anime-studio}
git clone --depth 1 https://github.com/timKofoed/anime-studio-tools "$ANIME_STUDIO"
# (add --branch <tag> to pin a specific release)
# If git is missing:
#   curl -fsSL https://github.com/timKofoed/anime-studio-tools/archive/refs/heads/main.tar.gz | tar -xz
#   mv anime-studio-tools-main "$ANIME_STUDIO"
bash "$ANIME_STUDIO/install.sh"            # core venv + LaMa + ffmpeg fallback
# bash "$ANIME_STUDIO/install.sh" --song --hf   # also song analysis and HyperFrames
bash "$ANIME_STUDIO/tools/smoke_test.sh"   # every line should say PASS
```

`install.sh` builds virtualenvs in `$ANIME_STUDIO/envs` and downloads the LaMa weight (`big-lama.pt`), anime face cascade (`lbpcascade_animeface.xml`), and MediaPipe Pose/Face Landmarker models (`pose_landmarker_lite.task`, `face_landmarker.task`, ~9.2 MB, Apache-2.0) into `$ANIME_STUDIO/models`. ffmpeg is used from the system if it has ffprobe and libx264; otherwise a static build is placed in `~/bin`, with the `imageio-ffmpeg` wheel as a last resort. First use also downloads model weights into `~/.rembg` and `~/.cache` (BiRefNet, Whisper, and, with `--song`, Demucs).

Disk: about 4 GB for the core, plus about 4.5 GB with song analysis. CPU only.

Run a tool with `$ANIME_STUDIO/envs/core/bin/python $ANIME_STUDIO/tools/<tool>.py --help`. Song analysis uses `envs/song/bin/python`.

Update an existing clone with `git -C "$ANIME_STUDIO" fetch --tags && git -C "$ANIME_STUDIO" checkout <tag>` and re-run `install.sh` (see `docs/anime-studio-setup.md`). `python3 $ANIME_STUDIO/tools/check_skill_drift.py --help` checks the install against the release tags and the skill bundle it is synced from. Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Diagnostic Report & Self-Evaluation

For a full line-by-line engineering audit of every script, installer, shared library, requirement pin, and QA checker in this repository (all 78 files — CLI interfaces, dependencies, explicit & hidden assumptions, magic numbers, live `smoke_test.sh` coverage, cross-cutting risk register, and prioritized hardening roadmap), open:

- **Repository file:** [`docs/tools-diagnostic-report.html`](docs/tools-diagnostic-report.html) (single-file, self-contained, offline-ready HTML)
- **View rendered in browser:** [Open via GitHub HTMLPreview](https://htmlpreview.github.io/?https://github.com/timKofoed/anime-studio-tools/blob/main/docs/tools-diagnostic-report.html) (or open `$ANIME_STUDIO/docs/tools-diagnostic-report.html` locally in any browser)

## Layout

| Path | What |
|---|---|
| `tools/` | scripts and pinned Python requirements |
| `examples/` | example scene, panel, timeline, phone and HyperFrames configs |
| `docs/` | full skill references (`docs/<skill-name>.md`) and [`tools-diagnostic-report.html`](docs/tools-diagnostic-report.html) |
| `docs/recipes/` | focused recipes read only when needed (index in `docs/recipes/README.md`) |
| `reference/` | HyperFrames `package.json` and lockfile from the tested install |
| `envs/`, `models/`, `node22/`, `hf/` | created by `install.sh` (not in git) |

## Licence

MIT. Upstream licences for rembg, BiRefNet, LaMa, MediaPipe (Apache-2.0), Whisper, Demucs, HyperFrames, GSAP, ffmpeg and others are listed in the comments and requirements files, and should be checked before commercial use. ElevenLabs is a separate service; review its terms if you use it.
