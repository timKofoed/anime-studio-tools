# Recipe: motion, speed, projectiles, magic and impacts

Read this only when a shot has a fast action: a throw, a shot (bow, gun, spell), a strike, a fall, a dash, an impact or a magic effect. It covers how to stage and prompt the action for GenerateVideo, what to check, and how to fix a failed take.

## Decision rule: composite in-scene or cut to the projectile
- **Default (normal shots): composite in-scene.** Keep the generated shot of the character, erase the model's version of the object, and add the object along a planned path with scripts and automatic checks (object-compositing.md). The model only has to do the body: draw, release, follow-through.
- **Cut to a follow/tracking shot of the projectile in flight** only when the shot is important or critical and the audience should follow the projectile (the hero's decisive shot, a spell that changes the fight). See "Prompt patterns" below.
- **Both can combine:** composite the release in-scene, then cut to the tracking flight shot, then to the impact.
- Regenerating with better wording alone is the last resort for fast objects: in the episode test, 2 of 3 generated arrow clips failed the path check.

## Why fast actions fail
The video model animates what it can see, slowly and continuously. A real arrow leaves the bow at tens of metres per second, so in a medium shot it crosses the frame in 1–2 frames at 24 fps. Asked for "he shoots an arrow", the model instead slides an arrow across the frame over a second or more and often detaches it from the wrong place. In the first episode (shot S34, 3:10–3:13) the arrow appeared next to the archer's head about 0.6 s after the draw and drifted slowly right at head height, never on the string-to-bow line. It read as floating, not shot.

Animation never shows fast things in continuous real time. It shows the **pose before**, the **result after**, and one or two frames of **energy in between** (smear, streak, speed lines), and it cuts.

## Principles that apply (short)
- **Anticipation → action → follow-through** (Disney's 12 principles). Wind-up or hold before, a very short action, then loose parts keep moving after: string vibrates, cloak and hair whip, the drawing hand flicks back.
- **Timing is the speed.** Few frames = fast and light, many frames = slow and heavy. Anime mixes timings inside one action: hold the tension pose (several frames per drawing), go through the fastest part in 1–2 frames, then hold the end pose (Kanada-style irregular timing).
- **Arcs.** Thrown objects and limbs travel on arcs; very fast things (arrows, bullets, beams) flatten to near-straight lines. Gravity only shows on slow or long flights (a lobbed rock, a falling book).
- **Smears and speed lines.** One stretched in-between, multiples along the path, or thin lines parallel to the motion stand in for motion blur. Speed lines go parallel to the path; for something coming at camera, use radial lines around it.
- **Impact frames and hitstop.** On contact: 1–4 frames of a white flash, inverted or black-and-white image, then a short freeze (about 2–4 frames) before the reaction. The flash sits on the contact frame, never before. Use sparingly (the biggest hits only), or it stops meaning anything.
- **Effects animate energy, not shapes** (Gilland). Explosions and bursts: extremely sudden start (3–6 frames), then slow settling and spreading. Magic can break normal physics on purpose, but it must be consistent within the shot (same colour, same direction of flow, same source).
- **Screen direction.** Keep a projectile's direction the same across cuts (left→right stays left→right), and the target on the side it is flying toward.
- **Itano circus.** For many projectiles (missile volleys, arrow storms, magic bolts) the excitement comes from the camera chasing the projectiles and the target dodging, with trails rather than detailed projectiles. Ask for trails and a moving camera, not individual detailed missiles.

## Prompt patterns for GenerateVideo
Split a fast action into shots instead of asking one clip to show it all, and **cut on the action** (the cut happens during the movement, so the eye carries it across).

**Projectile (arrow, thrown knife, bullet, spell bolt): two shots.**
1. *Release shot*, image-to-video from an approved frame of the shooter already at full draw / wind-up (`image_path`), so the arrow starts nocked and in the right place:
   `The archer holds at full draw, arrow nocked on the string at his cheek, shaft resting on the bow grip pointing right. Anticipation: he holds perfectly still for one second, string trembling. Then he releases: fingers open, the string snaps forward to the bow, and the arrow shoots instantly straight to the right along the line of the bow, leaving the frame within a few frames as a thin motion-blur streak with short speed lines. Follow-through: drawing hand flicks back past his ear, bow arm kicks slightly, string vibrates, cloak and hair whip. The arrow only travels forward from the bow, fast and straight, never floats, never drifts, never appears anywhere else. Only one arrow. Camera locked.`
2. *Flight shot*, a separate clip with only the projectile, side-on and tracked by the camera, background streaking, speed lines parallel to the flight, same screen direction as the release. Style the shot with a frame of the release shot as `<IMAGE_0>`:
   `Side-on tracking close-up of a single arrow in flight, left to right, point leading, perfectly straight and level. The camera tracks with it while the dark trunks behind streak past right-to-left as horizontal motion blur, thin white anime speed lines parallel to the flight path. At the end the arrow surges ahead and exits the right edge. No people, no hands, no bow, only the one arrow.`
3. Optional *impact shot*: start on the target a few frames **before** contact, arrow arriving in 1–2 frames, then impact flash + hitstop + reaction (debris, recoil). Or skip the impact and cut to the reaction.
- Cut from (1) to (2) 1–3 frames after the projectile leaves the bow; drop the slow part of (1) after the release. Measured POC: release clip frames 22–68 (47 frames, release at frame 43–44 of the cut) + flight clip frames 1–72 = 119 frames.

**Strike / punch / sword swing.** Anticipation pose (wind-up held) → the swing in a few frames with a smear or arc trail ("a bright curved slash trail follows the blade") → impact frame + hitstop → follow-through and reaction. For heavy hits split into wind-up shot and impact shot; for light hits one clip with "fast, snappy" timing words.

**Dash / charge.** Crouch (anticipation) → "launches forward and is gone in a blur, dust kicked up, speed lines" → cut to arrival at the destination. Never ask the model to show the whole run at speed.

**Fall / dropped object.** Name the gravity: "falls straight down, accelerating, lands flat on the ground, bounces once and settles". Light things (leaves, paper) flutter and drift; heavy things (book, knife) drop fast and do not float. A dropped knife lands point-first or flat, never hangs in the air.

**Magic.** Describe source, build-up, release and dissipation: "a faint green glow gathers in her palm for a second (build-up), then bursts outward in a sudden ring of light within a few frames, and slowly fades into drifting sparks." Give the colour and direction once and keep them identical in every shot of the same spell.

**Wording that helped:** `instantly`, `within a few frames`, `snaps`, `thin motion-blur streak`, `speed lines parallel to the path`, `follow-through`, `only one <object>`, `never floats, never drifts`, `camera locked`. State the start condition from the image (where the object is attached) and the only allowed path.

## Fixes, in order
1. **Composite the object** along a scripted path (object-compositing.md): the default for anything the model gets wrong in a busy shot.
2. **Split the shot** (release + flight, wind-up + impact) and cut on the action; use only the good frames of each.
3. **Trim**: drop the frames where the object drifts; a hard cut on the release is better than visible slow flight.
4. **Regenerate** with the patterns above (start from an approved frame with `image_path`, name the only path, add "never floats"), for the body motion rather than the object.

## Sources
- Twelve basic principles of animation (anticipation, follow-through, arcs, timing): https://en.wikipedia.org/wiki/Twelve_basic_principles_of_animation
- Smear frames (elongated in-betweens, multiples, smear trails): https://en.wikipedia.org/wiki/Smear_frame and https://blog.cg-wire.com/smear-frames/
- Smears in Japanese animation (subdued smears, speed lines parallel to motion, radial lines for motion toward camera): https://www.youtube.com/watch?v=5VgnF3QxTqM
- Kanada style: black-and-white impact frames, speed lines for weight, irregular timing: https://animetudes.com/2021/03/06/the-kanada-style-in-context/ , https://animetudes.com/2021/04/10/kanada-the-first-realist/ , https://www.otsulabs.com/blog/anime-styles-explained-kanada-norio-yutapon-and-more
- Itano circus (camera chases projectiles; trails, not detail): https://en.namu.wiki/w/%EC%9D%B4%ED%83%80%EB%85%B8%20%EC%84%9C%EC%BB%A4%EC%8A%A4 and https://www.youtube.com/watch?v=pgwORRFIiuE
- Joseph Gilland, *Elemental Magic* vol. I–II (effects as energy; sudden explosion start then slow settle; magic breaks physics deliberately): https://archive.org/details/elemental-magic
- Cutting on action: https://en.wikipedia.org/wiki/Cutting_on_action
- Arrow flight, archer's paradox (the arrow flexes around the bow and leaves along the line of the shot): https://en.wikipedia.org/wiki/Archer%27s_paradox
- Ones, twos and threes in anime timing: https://en.wikipedia.org/wiki/Limited_animation
