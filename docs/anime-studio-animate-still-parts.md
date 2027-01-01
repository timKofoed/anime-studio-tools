# Animate still parts

Give selected parts of a finished still a short looping motion: cut the element out, fill the hole it leaves, animate the cut-out (or a procedural effect), composite it back. Speech bubbles stay on top and never move. The same cut-out and plate tools feed anime-studio-comic-page-to-anime-scene.

## Workflow

### a. Pick elements sparingly
Only the parts that help the beat: breathing, a tool in use, fire, a wheel, a wing, water, hair. A still establishing panel can stay still.

### b. Segment
```bash
PY=$ANIME_STUDIO/envs/core/bin/python; T=$ANIME_STUDIO/tools
$PY $T/cutout.py PANEL.png --mask MASK.png --cutout CUT.png --model birefnet-general \
    --keep 120,40,420,500 --exclude 690,90,990,185
```
- **BiRefNet** (`birefnet-general`, about 1 GB, downloaded on first use). `isnet-anime` failed on inked comic art.
- `--exclude x1,y1,x2,y2` (repeatable) zeroes out bubbles and unrelated objects; `--keep` (repeatable, union) restricts the mask to a region. The largest connected component is kept.
- If a hand or tool needs its own motion, cut a second, tighter mask.
- `--on-green GREEN.png --green-size 1280x720` writes the cut-out on flat green for an image-to-video pass.

### c. Clean plate
```bash
$PY $T/clean_plate.py PANEL.png MASK.png --output PLATE.png --dilate 25 --model $ANIME_STUDIO/models/big-lama.pt \
    [--add-box 690,90,990,185]
```
Dilates the mask (kernel width 25 px) so LaMa also fills the fringe, then runs the TorchScript LaMa weight via `torch.jit` (about 4 s on CPU). `--add-box` (repeatable) adds rectangles to the fill, e.g. a speech bubble for an anime plate. Look at the plate: the hole must vanish with no smear left.

### d. Choose a method per element
| Motion | Method | Use for |
|---|---|---|
| Small, precise | local Gaussian displacement warp | tool strokes, breathing (scale the chest locally, never move the whole cut-out), hair sway |
| Texture / particles | procedural | fire flicker, embers, glow, water |
| Rigid / hinged | warp on its own cut-out | wheel rotation, wing flaps |
| Organic whole body | image-to-video (GenerateVideo from the green cut-out) | a weight shift, a head turn |
| Mixed | hybrid | i2v for the body, a warp for hands and tools so props don't smear |

Warps and procedural effects run on CPU in seconds; try them first. For i2v, put the cut-out on flat green, generate a short clip whose first and last frames match, then key it back with despill and a choked edge (`key_composite.py`).

### e. Composite
```bash
$PY $T/animate_parts.py --config panel.json --image PANEL.png --plate PLATE.png --cutout CUT.png --mask MASK.png --output OUT.mp4
$PY $T/key_composite.py --plate PLATE.png --i2v CHAR_GREEN.mp4 --output OUT.mp4 --x 200 --width 648 --protect 690,90,990,185
```
Layer order: clean plate → animated cut-out (feathered alpha) → additive light overlays → bubbles and lettering copied untouched on top (`protect` boxes).

### f. Loop
Whole seconds at a fixed rate (24 fps). Every periodic term (breath, stroke, flicker, particle life, wheel turn) must divide the loop length; the script warns otherwise and prints the mean difference between the wrap frame and frame 0 (near 0 = seamless; the test example gave 0.0000).

### g. QA
Composite onto plates decoded or piped as lossless frames (PNG), never intermediate `.jpg`. Check the pre-encode frames with `$PY $T/check_matte_leak.py --comp pre/ --plate plate/` (exit 1 lists frames with a box, seam or alpha bleed) before trusting a video review that reports a faint rectangle. No bright edge halo or green fringe; props stay rigid (cut a separate hand-and-tool layer if a knife bends); ink lines don't boil; no style drift; fire actually moves; invisible loop seam; every bubble unchanged and on top.

## Config
`elements`: `breath`, `stroke`, `fire`, `embers`, `glow`, optionally `wheel`, `wing`, each with `center`, `size`, `amplitude`, `period` (see the example). `protect`: list of `[x1, y1, x2, y2]`. The example is the "Rooftop garden" top panel (a woman watering plants): a chest breath and a watering-can stroke, with the bubble protected; 4 s loop, 96 frames.


Upstreams: rembg (MIT) https://github.com/danielgatis/rembg · BiRefNet (MIT) https://github.com/ZhengPeng7/BiRefNet · LaMa (Apache-2.0) https://github.com/advimman/lama
## Moving objects along an exact path (arrow, thrown weapon, magic shot)
When the video model makes a projectile float, drift or change shape, move the object by script instead and composite it onto the real frame: `key_object.py` (cut the object out of a green-screen frame), `path_guide.py` (draw the Bézier path and end mark as a guide image), `composite_object.py` (move, blur, remove the original, paste). Then run `check_path_motion.py` and `check_composite.py` (anime-studio-shot-qa); only the frames they list need a look. Steps and the rule for compositing in the scene or cutting to a follow shot: `$ANIME_STUDIO/docs/recipes/object-compositing.md`.

Bringing still comic/manhwa panels to life with code-rendered weather, light, particles, parallax and camera moves: `$ANIME_STUDIO/docs/recipes/code-rendered-shots.md`.

## Tools
After setup, run these from `$ANIME_STUDIO` (shared helpers such as `mvlib.py` also live in `tools/`):
- `$ANIME_STUDIO/tools/cutout.py`
- `$ANIME_STUDIO/tools/clean_plate.py`
- `$ANIME_STUDIO/tools/animate_parts.py`
- `$ANIME_STUDIO/tools/key_composite.py`
- `$ANIME_STUDIO/tools/objpath.py` (shared path maths), `key_object.py`, `path_guide.py`, `composite_object.py` (recipe object-compositing)
Examples:
- `$ANIME_STUDIO/examples/rooftop-panel.json`
- `$ANIME_STUDIO/examples/object_path_example.json`
