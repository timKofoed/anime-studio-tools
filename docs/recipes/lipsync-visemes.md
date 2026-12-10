# Recipe: viseme lip-sync (mouth shapes per sound)

Read this when a dialogue shot needs more than open/closed flapping: a medium or close shot where the mouth is clearly visible. The default `warp_lipsync.py` only retimes the generated mouth, so the mouth opens and closes in a generic way. This recipe gives the mouth a real shape for each sound, timed from the voice line itself.

## The mouth set (from existing charts, not invented)
Japanese TV anime uses the five vowel mouths あいうえお plus ん and closed: A wide open, I spread sideways, U small and rounded, E half open and spread, O round and open, N nearly closed, and closed for pauses and っ ([TOONIQ 口パク表](https://tooniq.co.jp/tools/lipsync-chart), [VTsuku Live2D aiueo](https://vtsuku.com/live2d-mouth-aiueo)). English charts (Preston Blair / Hanna-Barbera, [Gary C. Martin](https://www.garycmartin.com/mouth_shapes.html), [lobbyface viseme chart](https://lobbyface.com/articles/lip-sync-chart-mouth-shapes)) add M/B/P (lips shut) and F/V (teeth on the lower lip). We use seven plates:

| plate | anime | sounds | Rhubarb shape |
|---|---|---|---|
| M | 閉 | m b p, short pauses | A |
| N | ん | most consonants: k s t d n, and EE | B |
| E | え | eh, ae; also L | C, H |
| A | あ | ah (the widest) | D |
| O | お | oh, aw, er | E |
| U | う | oo, w | F |
| I | い (spread, teeth) | f v | G |
| rest | (the reference frame's own mouth) | silence | X |

Timing rules from the same sources: hold each mouth at least 2 frames at 24 fps (animating on twos; 2–4 frames per syllable is normal), and show a shape about a frame before its sound. The tool applies both (`--min-hold 2 --lead 1`).

## Method and why
Rhubarb Lip Sync ([repo](https://github.com/DanielSWolf/rhubarb-lip-sync); MIT, offline, macOS and Linux) gives the phoneme timing from the WAV and its text. The mouths are **plates**: edits of one real frame of the shot in which only the mouth changed. Each frame, `viseme_lipsync.py render` does five things:
1. **Tracks the face** from that frame. It uses optical-flow points plus OpenCV ECC affine with the mouth masked out, which follows zooms and slow head moves. The transforms are then smoothed over time (`--smooth 2.0`, sigma in frames; this also damps the small bob when the clip's own jaw drops).
2. **Touches only a tight mouth ellipse.** The ellipse runs from just above the lip line to just above the detected chin outline, and is cut to skin pixels only. Outline blobs that cross its rim (jaw, chin, hair) are protected. The jaw, chin, nose and hair are never changed.
3. **Removes the clip's own mouth** inside the ellipse, using cv2.inpaint from the surrounding skin.
4. **Pastes only the plate's mouth pixels** (lines, interior and teeth) with a 1 px soft edge, shaded to this frame's skin. Before that, each plate's mouth is anchored to the reference mouth: the same centre, the upper lip at the closed line, and no taller than 60% of the gap between mouth and chin. Thin plate lines are darkened to the clip's ink, and a closed plate whose line came out too faint is replaced by the reference mouth.
5. **Handles low confidence and silence.** When tracking confidence is low, it holds the original frame with no fades. In silence it keeps the original frame if its mouth is already closed.

The body motion is the original clip at normal speed, and nothing is retimed. Three other ways were rejected:
- Picking source frames that already have the right shape doesn't work, because generated clips almost never contain an O or U.
- Regenerating the clip per line gives no control over timing.
- MediaPipe face landmarks don't detect anime faces reliably.

Round 1 of the POC pasted a feathered 40%-of-face patch. It replaced the jaw and chin outline and the nose with the plate's, giving a displaced, doubled or soft jaw, and the generated mouths sat at different heights. The rules above fix those problems.

## Automatic alignment check (runs after every render)
`render` ends by running `viseme_lipsync.py check`, which can also be run on its own. The check tracks the face again with an **independent** tracker. That tracker uses only the face around the mouth (nose, cheeks and the sides of the jaw), leaves the chin out because the clip's jaw drops when its own mouth opens, and is smoothed over time. It then compares every composite frame with the original frame and writes `<out>_align.json`. The exit code is 1 on a fail. **Look only at the frames it lists; do not inspect every frame.** Each frame is failed for any of these reasons:

| reason | measure | default threshold (px at box scale, multiplied by face zoom) |
|---|---|---|
| `changed_outside_mouth` | pixels changed by more than 24/255 outside the ellipse plus a 5 px band | 15 px |
| `face_outline_changed` | changed pixels on outlines that cross the ellipse (jaw, chin, hair strands) | 15 px |
| `line_art_damaged` | Canny edges added or removed outside the ellipse, where pixels changed | 12 px |
| `mouth_touches_mask_edge` | mouth-line pixels on the ellipse rim (a cut-off mouth or leftover of the old one) | 10 px |
| `mouth_off_centre` | composite mouth centroid vs the plate's mouth centroid placed by the independent tracker | 6 px (measured noise: median 1.6 px, 95th percentile 4.6 px) |
| `mouth_jumped` | frame-to-frame change of that offset while the shape stays the same | 3 px |
| `hold_switch_pop` | the render switched between a held original frame and a composite | any |
| `check_tracking_lost` | the checker's own ECC correlation is below 0.6, so the frame can't be verified | — |

Output format (JSON):
```
{"verdict": "pass|fail", "frames": 244, "fps": 24,
 "failing_frames": [12, 13, ...],
 "failing_ranges": [{"frames": [12, 19], "time_s": [0.5, 0.833]}, ...],
 "by_reason": {"mouth_off_centre": {"count": 8, "ranges": [...]}, ...},
 "thresholds": {...},
 "per_frame": [{"frame": 0, "t": 0.0, "track_cc": 0.99, "outside_px": 0, "edge_px": 0, "border_px": 0,
                "mouth_offset_px": 1.2, "mode": "N", "reasons": []}, ...]}
```
`mode` is the plate pasted, `keep` (the original frame with a closed mouth in silence) or `hold` (the original frame, tracking lost). Tolerate a few frames with `--allow N`. On a fail, read `failing_ranges`, look at those frames only, then fix the cause:
- Move `--box` or `--frame`.
- Regenerate a bad plate.
- Split the shot into two keys.
- If the face turns, fall back to `warp_lipsync.py`.

## Steps (one speaking shot)
1. Pick a frame near the start where the face is frontal and the mouth is closed. Choose a square `--box` around the face, with the mouth in its lower half: `viseme_lipsync.py crop --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --out plates/S02/ref_face.png`
2. Make 7 plates with GenerateImage, each time with `ref_face.png` as the reference, 1:1: *"Edit the reference image: keep it pixel-identical (same character, face, eyes, hair, pose, framing, lighting, colours, line art) and change ONLY the mouth: {shape}. Anime cel-shaded style. Nothing else changes."* For {shape}, use one of these:
   - M: lips pressed together in a short flat line
   - N: barely parted lips, a sliver of upper teeth, not smiling
   - A: wide open, a tall rounded mouth with the dark interior and tongue showing
   - I: wide and spread, both rows of teeth showing
   - U: small, puckered and round
   - E: medium open, wider than tall, upper teeth showing
   - O: open, a round oval taller than wide

   Save them as `plates/S02/M.jpg`, `N.jpg` and so on. Look at all 7. If the head moved or changed, regenerate it. Only the mouth area is used, so changed eyebrows don't matter.
   Then check the plates before rendering: `$PY $T/check_plates.py --plates plates/S02 --out plates/S02/plates_check.json` registers each plate on the reference (ECC, mouth masked) and flags `missing`, `pose` (head moved or scaled > 4%), `jaw` (lower face around the mouth redrawn), `no_change` (open plate same as the reference) and `same_as` (two open plates alike). Regenerate only the plates in its `"regenerate"` list (exit 1 until it is empty).
3. Get the cues. `R=$($ANIME_STUDIO/tools/get_rhubarb.sh)`, then `$R -q -f json --extendedShapes GHX -d line.txt -o work/L01_cues.json lines/L01.wav`. That takes about 2 s per second of audio on CPU, and `-d` with the exact line text improves it.
4. Render: `viseme_lipsync.py render --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --plates plates/S02 --cues work/L01_cues.json --audio-offset 0.46 --frames 244 --out shots_vis/S02.mp4 --debug work/S02_vis.json`. Use the original clip, not the warped one. In scene.json, set `src` to the new file and keep `voice.offset` equal to `--audio-offset`. That's about 1 s per frame on CPU.
5. Check the result:
   - The alignment check above ran automatically and must say `pass`. If it fails, look at `failing_ranges` only.
   - `<out>_vis.json` holds the per-frame transforms, the modes, the anchoring and the line gain.
   - Run `sync_check.py clip shots_vis/S02.mp4 --audio lines/L01.wav --offset 0.46 --ref shots/S02.mp4`. The `--ref` flag locates the mouth from the original clip. In the POC this gave approved at −0.05 s.

## Limits
POC (episode 1, S02, 247 frames): the round-1 render failed the alignment check on 241 of 244 frames, for outlines changed outside the mouth and a changed jaw or chin. The current method fails on 0 frames and holds 0.

- Plates fit the pose of the reference frame. On big head turns, or when a hand or hair crosses the mouth, tracking confidence drops. The overlay then fades out and the original mouth shows, so pick another `--frame`, or split the shot into two keys.
- Use this only for one face per run. Faces smaller than about 80 px wide, or seen from the side, should keep `warp_lipsync.py`.
- The jaw and chin outline stay the clip's own, so the jaw does not drop for a wide A, and the clip's own jaw can still drop while the new mouth is small. To keep the mouth and chin readable together, big mouths are capped at 60% of the gap between mouth and chin.
- Override the map with `--map '{"B":"I"}'` (JSON) if a character's design reads better with teeth.
