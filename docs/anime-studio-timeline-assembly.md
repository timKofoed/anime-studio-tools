# Timeline assembly

Tool: `assemble_timeline.py` (below) with an example timeline. For one dialogue scene with re-voiced lines and a ducked bed, use `assemble_scene.py` (anime-studio-comic-page-to-anime-scene). For text, end cards and variants, use anime-studio-hyperframes-assembly.

## Rules
- Work in frames: 24 fps, every segment an integer frame count (a 3:43 cut is 5352 frames). Check the sum with `--dry-run` before rendering.
- Each segment has `src`, `in` (source in-frame) and `frames`. Reusing a source with another in-point is free.
- Every segment is normalised to one size (`"size": [1280, 720]`; use `[848, 480]` when all sources are 848x480), 24 fps, SAR 1, then encoded libx264 yuv420p CRF 18.
- `fade_out` (start, dur) ends one frame early so the **last frame is fully black** (YAVG 16 in limited range).
- Audio is encoded AAC 192k from 0 s. A longer song is trimmed with a fade matching the picture fade; a shorter one just ends. Never retime the video to fit the song.

## Usage
```bash
$ANIME_STUDIO/envs/core/bin/python $ANIME_STUDIO/tools/assemble_timeline.py timeline.json --dry-run
$ANIME_STUDIO/envs/core/bin/python $ANIME_STUDIO/tools/assemble_timeline.py timeline.json --report work/report.json
```
Then verify content: flashes with `measure_brightness.py`, overlays with `pixel_diff.py`, camera moves with `measure_motion.py`, cuts with `cut_detect.py` (anime-studio-shot-qa). Keep the previous delivery as `*_prev.mp4` and compare after a rebuild so only the intended ranges changed.

## Lessons
- A hard cut to black needs something visible on the frame before it; a glow that decays to black before the cut makes the cut invisible (black to black). Keep a residual of at least **0.4 YAVG above black** up to the cut, then check YAVG at cut−1 vs cut.
- "Song longer: trimmed" with no `fade_out` only trims the audio. That is fine when the song ends in silence anyway (check the silences list from song analysis); otherwise add a fade.
- A 31-input concat at 1280x720 took about 2 minutes.
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/assemble_timeline.py`
Examples:
- `$ANIME_STUDIO/examples/timeline.json`
