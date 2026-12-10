# Phone screen composites

Tools: `render_chat.py`, `composite_screen.py`, `ping_pong_extend.py` (below), with example specs.

## Plate
- Generate a static top-down shot of a phone on a table with a **blank white, fully lit screen**; the detector thresholds the white screen (>180).
- A short plate is ping-ponged automatically (`plate_start` shifts the in-point). A static camera hides the ping-pong.

## Chat image
- `render_chat.py chat.json -o chat.png`: emoji bubbles alternating left/right, image bubbles (memes) with rounded corners, reactions at corners, typing bubbles and spacers.
- Drawn at 4x and downscaled; glyphs and images are resized in **premultiplied alpha** (straight alpha leaves a dark rim around emoji).
- `render_reactions: false` exports reactions as sprites with positions in `chat.layout.json`, to pop in at exact times.
- Older messages go above; leave gaps so each swipe reveals one item.
- Emoji fonts lack some concepts: tell the user about substitutions.
- Memes or known images: only use images you have the right to use, and note the source URL in the delivery note.

## Composite
`composite_screen.py phone.json -o phone.mp4` (`--help` for the full spec):
- The screen quad is detected per frame and **locked to its average** (tracking jitters). Shrunk to 0.95, mask eroded 5 px and feathered with a 9 px blur, so no seam. The frame is upscaled 2x and cropped centred on the phone (a closer framing); a slow zoom creep is the only sign of ping-pong.
- Scroll curves: `hold`, `ease_const` (quadratic ease-in, then constant px/s with no deceleration; about 53 px/s reads as a slow self-scroll), `swipe` (2 s human flick, `(1-e^{-k u})/(1-e^{-2k})` with k=4: fast attack, exponential ease-out; a smaller `to` reveals older messages).
- States: `dark` (near-black with a faint diagonal sheen, on a slightly larger plate-tracking quad so no white edge shows), `on` (instant), `dim` (fades to dark over the interval). Overlays in content or screen space. Typing indicator. Fade-out to full black on the last frame. `content_video` for animated screens (render at the screen size, e.g. 360x760).

## Verify
Pixel-difference check on the screen region of the final cut (anime-studio-shot-qa `pixel_diff.py`): events change exactly at their frames. Close-up contact sheet (crop around the phone): no dark borders around bubbles, no white rim around a dark screen, memes readable.

## Physical correctness
- Check which side of the phone faces the camera before adding screen light. A face-down phone lights only as a soft spill on the table from its screen side, never on its back or rim.
- No moving cut-outs: a phone sprite jittered over a still plate reads as a sticker. Vibration has to be generated in camera.
- If it can't be done physically right, generate the shot or drop the beat.

## Examples and tools
## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/render_chat.py`
- `$ANIME_STUDIO/tools/composite_screen.py`
- `$ANIME_STUDIO/tools/ping_pong_extend.py`
Examples:
- `$ANIME_STUDIO/examples/chat.json`
- `$ANIME_STUDIO/examples/phone.json`
