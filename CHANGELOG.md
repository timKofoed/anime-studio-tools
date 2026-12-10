# Changelog

## Unreleased (after v1.3)

- `check_skill_drift.py`: the file comparison now ignores install-pin version strings (`--branch vX.Y`, `refs/tags/vX.Y.tar.gz`, the `anime-studio-tools-X.Y` tarball folder, "Pin the `vX.Y` tag", "at tag `vX.Y`", "check out vX.Y"). A tag cannot contain docs that name itself. Such files get an INFO line. The bundle's pinned tag must still equal the checkout's tag, which is checked separately. New `--self-check` flag.

## v1.3

Merges the lessons that were only in local copies of the skills into the docs, and adds a drift checker. Synced from the Comic to Anime Studio bundle.

- New `tools/check_skill_drift.py`: checks that an install is on a release tag with no local edits, is not behind the latest release, matches the tag pinned in the bundle, equals what the bundle would sync, and that local pointer skills hold no script copies and reference `$ANIME_STUDIO`. One DRIFT line per problem; exit 1 on drift.
- `analyze_song.py --heard-as variant=word` (repeatable): extra fuzzy matches for re-detection when Whisper hears an odd word as something else. Complements `--alias`; both are opt-in.
- Docs:
  - `anime-studio-eleven-labs-usage`: new reference section with the full audio-tag catalogue and measured pauses, model billing, the very-short-SFX method (request 1.3×, trim at −40 dB), QA checks (near-silence, tonal combs, clipping, decoded peak after lossy encoding), loop seams, music parameters, credit-meter lag, voices API, dos and don'ts, open questions.
  - `anime-studio-generated-footage`: generation lessons (face-down phone glow wording, wet-glass bias, hand near an object, vehicles, multi-subject prompts, bone-plate skull check, cached-image re-read, whole-master QA sheet with `-fps_mode vfr`).
  - `anime-studio-light-flash-effects`: relative-threshold tracking formulas, silhouette fill, ≥30 px clearance for background lights, reference brightness numbers.
  - `anime-studio-song-analysis`: reference section on half-time felt bars, parentheses, re-detection scoring, failure modes and accuracy caveats.
  - `anime-studio-music-video-workflow`: explicit review-or-straight-through question with an optional idea-partner step, reuses (R), timed lights in post (`rectlight`), grade numbers, why the QA gate exists.
  - `anime-studio-timeline-assembly`: ≥0.4 YAVG residual before a cut to black, trim-without-fade note.
  - `anime-studio-ultra-slow-camera-moves`: measured pan-speed table and reference verification numbers.
  - Smaller additions to editing-craft, song-meaning-concept, phone-screen-composites, hyperframes-assembly, still-image-compositing and setup (update steps, drift check, off-box system packages).
- `.gitignore`: also ignore `hf/`, the `node22` symlink and the unpacked `node-v*/` folder that `install.sh --hf` creates.

## v1.2

Lessons from the 53-shot episode run (warp lip-sync fixes, word-level `transcribe_check`), references from cut-outs only, recipes for motion and effects, SFX/foley (`make_sfx.py`), viseme lip-sync, automatic lip-sync check (`sync_check.py`), object compositing, and the QA gate (`qa_gate.py`, `assemble_scene.py --qa/--qa-skip`).

## v1.1

Full skill docs in `docs/`; install retargeted at v1.1.

## v1.0

Initial public release.
