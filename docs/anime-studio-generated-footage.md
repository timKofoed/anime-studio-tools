# Generated footage

Parameters and quirks: anime-studio-grok-imagine-usage. Tools: `extract_last_frame.py`, `chain_extensions.py` (below), QA tools in anime-studio-shot-qa.

## Pieces and chaining
- One 7–13 s piece per slot (duration up to 15 s) usually beats chaining. Retime with frame blending to fit a slot: 0.7–0.9x is invisible on slow motion.
- To extend: `extract_last_frame.py piece.mp4 last.png`, then image-to-video with `image_path` = last.png, the same mood words and "continue the same …" motion wording.
- Join: `chain_extensions.py p1.mp4 p2.mp4 p3.mp4 -o shot.mp4 --size 1280x720 --fps 24 --frames N`. It scales to one size, drops each continuation's duplicate first frame and prints the join indices (needed for drift cancellation).
- Extensions drift (framing, subject position, pan speed): check the whole chain.

## Prompting
- Hard constraints in every prompt, extensions too ("no people", "only this one person", "no text").
- Setting, lighting, weather, camera height and move, mood ("melancholic, film grain").
- Continuity with an earlier shot: pass its frame as a reference ("styled like <IMAGE_0>").
- Strongly coloured subjects come back saturated: fix in the grade, not by regenerating.
- Dark scenes: prompt "low key" and let the grade crush them.
- Weather "gust" prompts can spawn animals; physical actions ("phone vibrates and slides") overshoot. Ask for gentle versions ("moves a few millimetres") or do it in post.
- Name vehicles and places exactly so interior and exterior shots match.

## Recurring characters
- One fixed character block (every garment with colour), pasted verbatim.
- One approved reference still or model sheet per character, passed as `reference_image_paths` on every clip they are in; image-to-video from an approved frame for continuing shots.
- Contact sheet of all a character's clips side by side; reject drift and regenerate rather than patch.

## QA checklist before a clip is used
Step through every frame of the used range, hardest on the first and last ~24 frames:
- Stray subjects (animals or people nobody asked for).
- Physics: hands or objects passing through each other, floating objects, feet running on air or sliding against the ground. For flying or zero-G shots, explicitly prompt tucked, trailing, or weightlessly floating legs so the generator does not cycle running legs in mid-air; verify with `check_locomotion.py`.
- Eye-line and gaze: for tender two-shots requiring mutual eye contact, generate a **clean eye-level starting still**, verify with `check_gaze.py --mode mutual`, then animate via locked-camera I2V (`image_path`) — this outperformed T2V even with a separate `make_gaze_guide.py` diagram reference (see `docs/anime-studio-grok-imagine-usage.md`). Always inspect `*_gaze_sheet.png` before accepting.
- Location coherence (interior matches exterior).
- Device orientation (which side of a phone faces the camera).
- Character drift, text or logos, panel borders, bubbles.
A failing clip is regenerated or replaced; record it as a caveat only if regeneration also failed. Never call a flaw "intentional".

The reference below has the prompt wording that fixed real failures (face-down phone glow, wet-glass bias, hand near an object, vehicles, multi-subject prompts), the skull/face check on bone plates, the cached-image re-read note, and a whole-master QA-sheet recipe (`-fps_mode vfr`).

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/extract_last_frame.py`
- `$ANIME_STUDIO/tools/chain_extensions.py`

## Reference: generation lessons (measured on earlier music videos)

### Pieces and sizes
- GenerateVideo is a direct built-in tool. Independent pieces can run in parallel: batches of about 10–12 worked; 18 at once timed out (the last 4 failed at about 840 s). Re-runs in 3s.
- Older 6 s pieces were about 145 frames at 24 fps. Text-to-video without references has come back 848x480; image-to-video extensions 736x416 or 848x480. Check every clip, never assume, and scale to one size in assembly.
- Generate more than you need (for example 3 pieces ≈ 17.9 s for a 13–16 s slot, or one 15 s piece for a 10 s slot) and trim.
- Object placement ("on the right side", "one boot lying on its side") is followed only loosely: regenerate once or twice, then accept and note it.

### Prompt wording that fixed real failures
- **In-camera light events** work when described as gradual: "landing lights switch off one by one from the top down, centre stays brightest" gave a clean fade with no post mask; "lamp light slowly warming" also came through. Timing is loose, so use this only for in-clip events, not exact hits (anime-studio-light-flash-effects).
- **Face-down phone buzzing:** "warm glow on the wood under its edge" gave a bright halo ring around the whole rim (wrong). Adding "very faint, dim, barely visible, no bright ring, no halo, back and sides stay dark, no light between bursts" gave a believable faint spill on one edge. A face-up phone with "blurred out-of-focus message bubbles, no legible text, screen turns off" worked first time.
- **Wet-glass bias:** a window shot made from a reference frame that had rain kept rain streaks even when asked for snow. "Glass perfectly clean and dry, no raindrops, no streaks" plus "big white snowflakes drift in the air over a snow-covered courtyard" fixed it. Reference frames carry their weather.
- **Hand near an object:** "stops a few centimetres short, never touches" still brings the fingertips visually to the edge of the object. Accept only if the fingers stay in front of it (depth-consistent); check at full resolution every 6 frames.
- **Vehicles and places:** name them exactly in both the interior and the exterior prompt ("single-deck city bus ... through the bus windows a wet city street with shop fronts and parked cars"); otherwise a bus interior can be paired with a train exterior.
- **Multi-subject prompts** drop the smaller subject (a cabin interior lost the dog). Re-prompt with the missing subject first, "clearly visible and large in frame".
- **Weather gusts** can spawn animals (a wolf ran through a gust shot). Use the clean span and do the gust in post.
- **Physical actions overshoot:** "phone vibrates and slides" sent it off the table. Ask for "slight buzz, moves a few millimetres", or drop the beat. Do not fake it with a jittered cut-out sprite: that was rejected because it looked like a pasted sticker.
- **Strongly coloured subjects** come back saturated; if the palette must stay monochrome, desaturate in the grade (saturation ≈ 0.08) instead of regenerating.
- **Dark scenes:** prompt "low key" and let the grade crush them; plates at a mean luma of about 0.05–0.15 were usable.

### Checks that caught real problems
- Bone, carcass and silhouette plates: check frame by frame for skulls or faces hiding in the shapes. Rib and vertebra prompts with "no skull" were clean.
- Stray subjects at the ends of clips (a horse walking in during the last second), hands passing through mug handles, interior/exterior mismatches, and light faked on the wrong side of a phone were all found only by stepping through every frame of the used range.
- Character consistency held with one back-view reference still plus the verbatim character block in every prompt (5 clips kept beanie, jacket and build). Small details such as the number of stripes on a garment still varied: note it rather than chase it.
- Stills returned by GenerateImage may not be readable from Shell: pass the returned path straight to `image_path` / `reference_image_paths`, and for pixel work (masks, positions) use frame 0 of an image-to-video clip made from the still.
- When reading an image back for inspection, use a new filename for every re-render: re-reading the same path can show a cached image.

### QA sheet for a whole master
- Per clip: `bash $ANIME_STUDIO/tools/qa_sheet.sh clip.mp4 sheet.png 6` or labelled frames with `sheet_frames.py` (anime-studio-shot-qa).
- Whole master in one go (label × 6 = frame number):
  `ffmpeg -i master.mp4 -vf "select='not(mod(n\,6))',scale=170:-2,drawtext=text='%{n}':x=4:y=4:fontcolor=yellow:fontsize=12,tile=10x12" -fps_mode vfr sheets/out_%02d.png`
  Without `-fps_mode vfr`, ffmpeg duplicates frames to keep the frame rate and writes dozens of useless sheets. If ffmpeg lacks `drawtext`, drop that filter and count tiles.
