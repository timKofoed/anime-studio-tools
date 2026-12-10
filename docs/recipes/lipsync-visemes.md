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
Phoneme timing comes from [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync) (MIT, offline, runs on macOS and Linux), given the WAV and its text. The mouths are **plates**: edits of one real frame of the shot in which only the mouth was changed, so line art, colour and face shape match the shot. Each frame, `viseme_lipsync.py` tracks the face from that frame (optical-flow points plus OpenCV ECC affine, with the mouth masked out; it follows zooms and slow head moves) and pastes the plate's mouth area with a feathered mask and a colour match. The body motion is the original clip at normal speed; nothing is retimed. Three other ways were rejected: picking source frames whose mouth already has the right shape doesn't work because generated clips almost never contain an O or U; regenerating a clip per line doesn't control timing; and MediaPipe face landmarks don't detect anime faces reliably.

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
3. Get the cues. `R=$($ANIME_STUDIO/tools/get_rhubarb.sh)`, then `$R -q -f json --extendedShapes GHX -d line.txt -o work/L01_cues.json lines/L01.wav`. That takes about 2 s per second of audio on CPU, and `-d` with the exact line text improves it.
4. Render: `viseme_lipsync.py render --clip shots/S02.mp4 --frame 5 --box 370,70,320,320 --plates plates/S02 --cues work/L01_cues.json --audio-offset 0.46 --frames 244 --out shots_vis/S02.mp4 --debug work/S02_vis.json`. Use the original clip, not the warped one. In scene.json, set `src` to the new file and keep `voice.offset` equal to `--audio-offset`. That's about 1 s per frame on CPU.
5. Check the result:
   - The debug JSON gives `track_failures`, `low_confidence_frames` and the shape string.
   - Make a close-up contact sheet of the face.
   - Run `sync_check.py clip shots_vis/S02.mp4 --audio lines/L01.wav --offset 0.46 --ref shots/S02.mp4`. The `--ref` flag locates the mouth from the original clip. In the POC this gave approved at −0.01 s.

## Limits
- Plates fit the pose of the reference frame. On big head turns, or when a hand or hair crosses the mouth, tracking confidence drops. The overlay then fades out and the original mouth shows, so pick another `--frame`, or split the shot into two keys.
- Use this only for one face per run. Faces smaller than about 80 px wide, or seen from the side, should keep `warp_lipsync.py`.
- The jaw and chin outline stay the clip's own. For a wide A on a close-up, the jaw does not drop.
- Override the map with `--map '{"B":"I"}'` (JSON) if a character's design reads better with teeth.
