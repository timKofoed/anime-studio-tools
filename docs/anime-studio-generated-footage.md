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
- Physics: hands or objects passing through each other, floating objects.
- Location coherence (interior matches exterior).
- Device orientation (which side of a phone faces the camera).
- Character drift, text or logos, panel borders, bubbles.
A failing clip is regenerated or replaced; record it as a caveat only if regeneration also failed. Never call a flaw "intentional".

## Tools carried by this skill
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/extract_last_frame.py`
- `$ANIME_STUDIO/tools/chain_extensions.py`
