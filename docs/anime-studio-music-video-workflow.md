# Music video workflow (end to end)

Related skills: anime-studio-song-analysis → anime-studio-song-meaning-concept → anime-studio-editing-craft → anime-studio-generated-footage / anime-studio-grok-imagine-usage → post skills (anime-studio-ultra-slow-camera-moves, anime-studio-light-flash-effects, anime-studio-phone-screen-composites) → anime-studio-timeline-assembly or anime-studio-hyperframes-assembly → anime-studio-shot-qa.

## 0. Intake (always)
Ask for:
- The song audio (WAV best, then M4A, then MP3) and confirmation that the user has the rights to use it.
- The full lyrics. Anything in `[]` is a direction, not sung; anything in `()` is optional background vocal or ambience and must not be relied on.
- The style prompt, if the song was generated (loose mood reference only; the measured audio wins).
- Hard constraints: faces or not, palette, time of day, setting, anime style or not, recurring characters.
- Ask one explicit question: **review the clip plan first, or build straight through ("yolo")?**
  - **Review:** analyse, draft the clip plan (absolute start/end, frames, content, cut type, lead or lag, reason), optionally refine it with an idea-exploration bot or teammate if one is available, then show it and wait. The user may ask for alternatives to specific clips. Build only after they approve.
  - **Straight through:** plan (optionally refine with the idea partner), generate and compile without interrupting, then deliver the cut with notes.

## 1. Analyse, then concept
Run song analysis, then the concept step (meaning brief, at most 3 questions with defaults, feeling map, one backbone world, recurring locations, 2–3 motifs, mode-tagged clips). Never illustrate the lyric line by line.

## 2. Test clips first
2–3 short test shots (and model sheets for recurring characters) before committing. Show them and let the user pick a direction.

## 3. Timeline in absolute frames
One table: start–end (absolute seconds), shot, source file, in-point, frame count; every segment an integer number of frames at 24 fps. When the user says "until 1:18", convert to frames and re-derive every later start. Restate the table when it changes. Reuse shots with new in-points.

## 4. Keep every piece
Never overwrite generated pieces or renders. Keep `assets/` (raw generations) and `work/` (plates, composites, per-segment renders) so a later tweak is a re-stitch, not a regeneration. Keep the previous cut as `*_prev.mp4`. When the user asks for a regeneration, regenerate rather than patch.

Useful pattern: one render script per video with one function per clip, `f(i, n)` → a float frame, which makes dissolves across cuts (render the neighbour's pre- or post-roll) and preview sheets cheap; label preview frames with `sheet_frames.py`. Clear frame caches per clip; 3–4 workers at most on 15 GB RAM (caching decoded float32 frames of many plates OOM-killed a renderer silently: its log just stopped).

**Reuses (R):** for recurring locations, make reference stills first (character, animal, one master per location), then image-to-video from them. A reuse re-reads the same raw clip with a new grade or framing (e.g. clip 19 = clip 3 colder, re-framed 1.06x); mark it R in the plan.

**Timed lights in post** (a window clicks on, other windows answer, a synced flicker, a strip light dies, a torch beam under a door): draw them as soft rectangles on a window grid measured from a gridded overlay of frame 0 (a `rectlight()` helper: a filled w×h rectangle blurred with σ≈1.5 px plus 0.25 × the same rectangle blurred with σ = max(w, h) as a halo, added to the float frame × light colour × an on/off amplitude ramp), or auto-mask the bright components. Check occlusion (anime-studio-light-flash-effects).

## 5. Verify by measurement
Total length and every boundary (assembly report), flash timing (`measure_brightness.py`), screen and overlay events (`pixel_diff.py`), camera smoothness (`measure_motion.py`), cuts (`cut_detect.py`), audio offset (`audio_sync.py`), contact sheets of every new or changed shot (`qa_sheet.sh`, `sheet_frames.py`; actually look). Song longer than the video: trim with a fade matching the picture fade. Never retime the video to the song.

## 5b. QA gate (mandatory before delivery)
- Every used clip passed the generated-footage QA checklist (stray subjects, physics, location coherence, device orientation, character drift; all frames, ends especially).
- Every local composite passed the light-flash-effects "local composites break scenes" checks (occlusion, no visible masks, no stepped ramps, no moving cut-outs).
- Every recurring element has a stated meaning in the concept brief.

## 6. Deliver
Send the video first, then a short note: timings as built (measured), what was made in post (composites, digital moves), and honest caveats (drift, flat post-flashes, framing differences). No hype.

## Lessons
- Near-black procedural plates (empty water, a single light, stars) are better built procedurally than generated: consistent, frame-exact, artefact-free. Generate subjects.
- Retiming with linear frame blending at 0.7–0.9x is invisible on slow motion and stretches pieces to longer slots.
- Brightness: "very dark with small lights" was too dark. A grade that lifts the mids (gamma 0.85 with a soft shoulder, saturation 0.6, a light blue tint) gave a mean YAVG ≈ 37/255 that read well. Then measure first/last-frame luma per segment and pull outliers (snow or dawn plates came back at 75–93) toward ~55–65 by gain; keep only intentional jumps (into a peak, out of a near-black hold).
- The QA gate (5b) exists because a review found 8 problems that it would all have caught: an animal walking in at a clip's end, a hand through a mug handle, a bus inside / train outside, a cut-out phone that looked like a sticker, light faked on a phone's back cover, a lamp glow floating over a passer-by, stepped oval darkness, and a companion animal that contradicted the song's loneliness.
