# Grok Imagine usage (GenerateImage, GenerateVideo)

GenerateImage and GenerateVideo are built-in Grok Bot tools: nothing to install. Their schema can change, so read the current tool description before the first call in a session.

## References
- `reference_image_paths`: a list of images (model sheets, setting plate, a prop). Cite them in the prompt as `<IMAGE_0>`, `<IMAGE_1>` … in list order.
- `image_path` (image-to-video, or an edit of one image): it becomes `<IMAGE_0>` and the references then start at `<IMAGE_1>`.
- Pass a returned still's path straight back as a reference. Some returned paths are not readable from Shell; if you need pixels for post work, use frame 0 of an i2v clip made from the still, or download what the tool gave you.
- **Character sheets and backgrounds come from the comic cut-outs.** Pass the cut-out (or the clean plate) in `reference_image_paths` when making each model sheet and setting. Do not design characters from text alone: that drifts from the comic.
- If a call answers "Could not read <path>" for a reference, check that the file exists, is a normal PNG or JPG and is under /workspace, then wait and retry. This error has turned out to be a transient connection drop. If it keeps failing, stop and report it; do not switch to text-only designs.
- **Preflight:** before generating shots, make one test image with each cut-out reference and confirm by eye that the design was used (hair, eye colour, costume).
- A generated image comes back as a path under the bot's assets store, which can be passed straight back as a reference. So make each sheet from its cut-out once, save the returned sheet path in the project notes, and reuse those sheet paths for every shot.

## GenerateVideo
- `duration` 1–15 s. 4–9 s per shot is the sweet spot for dialogue; generate more than the slot needs and trim.
- `aspect_ratio` `16:9` for scenes. `resolution` `720p` gives 1280x720; **1080p is not available with `reference_image_paths`**.
- Measured output (Dec 2026): 1280x720, 24 fps, 121 frames for a 5 s request, plus an extra cover-image video stream. Always take `0:v:0` (`ffmpeg -map 0:v:0`); count frames with ffprobe, never assume.
- Text-to-video without references has come back 848x480 and image-to-video extensions 736x416 or 848x480: check every clip and scale to one size in assembly.
- Batches: about 8–12 parallel calls; 18 at once timed out at ~840 s for the last few. Re-runs in 3s.
- Clips carry generated speech and sound. For dialogue the mouth timing is useful; the voice is replaced (anime-studio-comic-page-to-anime-scene, step g).

## GenerateImage
- Model sheets, setting plates, props, reference stills for recurring characters and locations. Plain grey background for sheets.
- Inspect every sheet before using it: a feature on the sheet shows up in every shot.

## Prompting rules that held up
- One fixed **style prefix** and one fixed **character block** per character (hair, face, build, every garment with colour, footwear, props), pasted **verbatim** into every prompt. Never paraphrase between shots.
- Name who is allowed in frame ("Only these two people"); multi-subject prompts drop the smaller subject, so describe it first and "clearly visible".
- Negatives on every call: no comic panels, no panel borders, no speech bubbles, no text, no subtitles, no logos.
- Normal camera language: wide, MCU, CU, push-in, locked-off.
- Gradual in-camera light changes work ("lamp light slowly warming"); exact timing does not (anime-studio-light-flash-effects).
- Placement ("on the left") is followed loosely: regenerate once or twice, then accept and note it.
- Fast actions (shots, throws, strikes, falls, dashes, impacts, magic): read `docs/recipes/motion-and-effects.md` first.

## What the generator cannot do (do it in post)
- Very slow, steady camera moves (anime-studio-ultra-slow-camera-moves).
- Exact text, chat UIs or emoji on screens (anime-studio-phone-screen-composites).
- Exact light timing (anime-studio-light-flash-effects).
- Counted or timed events, frame-exact sync to audio.

## Check every clip
Contact sheet and full-resolution steps through the used range, ends especially (anime-studio-shot-qa): stray people or animals, physics errors (hands through objects), costume or face drift, text or logos, wrong orientation of devices. Regenerate failures; record only what still fails after regeneration.
