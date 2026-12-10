# Editing craft (24 fps)

## Core rules
1. Measured sync is a reference point, not a cut target. Deliberate near-alignment reads as human.
2. Offsets: ±2–4 frames reads as "almost on"; 6–12 frames is clear anticipation or lag; 12–48 frames (1–4 beats) is a sound bridge. ±1 frame is noise; from about 2 frames off it starts to read.
3. J-cut: the audio arrives before its picture. L-cut: it lingers after the cut. Let lyric-literal images lag their words by half a beat to two beats.
4. Plan cuts on phrase boundaries (4 or 8 bars), then nudge each by −6 to +6 frames. Off-beat cuts make the on-beat ones hit harder. Movement in a shot can carry the beat instead of a cut.
5. Keep exact frame-on hits for 2–3 moments per song, usually the biggest energy jumps.
6. Prefer long holds; for painful subjects use restraint. Speed up only when the song truly asks for it.
7. Transitions: hard cut by default; dissolve to pass time; dip to black for weight or an ending; smash cut for shocks.
8. Emotion first, then story, then rhythm (Murch's Rule of Six). Use match cuts to join scenes. Choose literal or counterpoint imagery per lyric on purpose.

For dialogue scenes: give each line its own shot when you can, cut on the reaction rather than mid-word, and let a line's tail run 6–18 frames over the next shot (L-cut) when the reaction matters.

## Suggesting clips
Choose clip CONTENT with anime-studio-song-meaning-concept first; this skill handles timing. For each clip give absolute start and end, frame count, content, cut type, and the intended lead or lag in frames with the reason. Ask the user how tight they want the sync, and if they have a finished video they like, measure its cuts (scene detection + beats) and follow its habits.

## Reference
The full reference is [references/editing-reference.md](references/editing-reference.md). Read it before planning cuts or imagery.


Context: generated footage at 24 fps. Perfect sync on every cut feels mechanical; things that "almost line up", with sound arriving a little before or after the picture, read as human. This file covers the craft behind that choice, with practical numbers. Ask the user how tight they want the sync.

## 0. Frame arithmetic (24 fps)
- One beat in frames = 24*60/BPM. At 90 BPM a beat is 16f, at 120 BPM 12f, at 129 BPM 11.2f, at 140 BPM 10.3f.
- One 4/4 bar = 4 beats (45f at 128 BPM). A phrase is usually 4 or 8 bars, i.e. roughly 7.5 to 15 s at 128 BPM.
- 1 frame of error is invisible. 2 or more frames is where it starts to read differently (Barry Salt). So use offsets of 2 frames or more on purpose. Treat ±1f as noise.
- Non-integer beat lengths drift if you only count frames, so always check against the waveform or onset times.

## 1. Sound bridges, J-cuts and L-cuts
- **J-cut (sound leads picture):** the next shot's sound starts before its image appears. It pulls the viewer forward and creates anticipation ("I hear it, then I see it"). In a music video the "sound" is usually the lyric or musical event that the next shot illustrates, so the picture cut lands after the word or hit.
- **L-cut (picture leads, or sound lags):** the outgoing sound continues under the new picture. It smooths the cut, lets a line settle, and gives a reaction or afterglow. In a music video, the cut arrives before the word or hit that belongs to the new shot... or the image of the old idea stays while the song has already moved on.
- **Sound bridge:** the umbrella term. Sound carries across a cut or scene change and links the two sides.
- Typical ranges (dialogue and ambience practice):
  - J-cut lead: 4–12f for dialogue; Salt's recipe is a lead of about 8–20f on the incoming shot.
  - L-cut tail: 6–18f; ambience 12–24f.
- Ranges for music video, for a loose, human feel:
  - "Almost on": ±2–4f (felt as on the beat, but loose and human).
  - Clear anticipation or lag: 6–12f (about a half to a full beat at 120–130 BPM).
  - Bridge: 12–48f (1–4 beats). You hear the lyric idea, and the image arrives a bar later, or the image arrives early and the music catches up.
- Classic film data: L-edits were historically more common than J-edits, because they show a reaction while the line lands.

## 2. Beat vs off-beat vs phrase
- **On the beat** (transient, kick or snare): punchy and visible. Use it for drops, choruses and short bursts. Many editors place the cut 1–3f before the transient, because a cut exactly on the transient can feel late (Mineral Sound, MediaScaleUp).
- **Off the beat / syncopated:** this avoids predictability, and it makes the on-beat cuts hit harder when they do come. It feels looser, more human, more "found". It suits verses and atmospheric parts.
- **On the phrase or downbeat:** cut on bar 1 of a phrase or at section changes. This is the durable default. Cutting on every beat soon reads as noise (at 120 BPM that's a cut every 0.5 s).
- **Rhythm without cutting:** put movement in the shot on the beat (a camera settling, a light flash, a head turn) instead of a cut. "Something will always be on the beat."
- Practical mix: Mineral Sound cuts on visual cues and on audio cues in roughly equal measure. Too many audio cues gets repetitive, and too many visual cues loses the music.

## 3. Anticipation vs delay: how it feels
- **Cut early** (picture before the sound event): tension, foreshadowing, eagerness, "the image knows what's coming". Very early (more than a beat) reads as a bridge or an omen.
- **Cut late** (picture after the sound event): reflection, weight, the feeling of a consequence or a memory catching up. It suits painful lines, because the listener hears the line first and then has to look at it.
- **Exactly on:** emphasis, a "statement". Save it for moments you want to underline.
- Rule of thumb: mostly loose (2–6f) with a few deliberate exact hits beats either all-exact or all-random.

## 4. Rhythm and pacing
- Shot length should follow section energy, not the BPM alone. A fast song can still hold shots for 4–8 bars.
- Common pattern: verse uses long holds (2–4 bars or more), the pre-chorus starts accelerating (halving shot lengths), the chorus is fastest (1–2 bars, occasionally single beats in short bursts), and the bridge or breakdown decelerates sharply (one long take, or a dissolve).
- **Accelerating cut rate:** builds tension into a drop or chorus (for example 4 bars → 2 → 1 → ½).
- **Decelerating cut rate:** release, exhaustion, resignation. The edit "breathes out".
- Vary shot lengths within a section too. Identical lengths make a metronome, and the viewer starts predicting the cuts.
- With generated footage, clips are often 5–10 s. Let the clip length push toward holding shots rather than chopping everything to fit.

## 5. Murch's Rule of Six (In the Blink of an Eye)
Priorities for a cut, with Murch's weightings: **Emotion 51%, Story 23%, Rhythm 10%, Eye-trace 7%, 2D planarity 5%, 3D spatial continuity 4%.** When you must give something up, sacrifice from the bottom: never emotion for story, never story for rhythm. "What they finally remember is... how they felt." In practice, a cut that feels right but sits 6 frames off the beat beats a cut that is beat-perfect but emotionally wrong.

## 6. Match cuts, graphic and motion matches, cutting on action
- **Match cut:** the two shots share a shape, motion, colour or idea (the bone becoming a satellite in 2001; an eye becoming a landscape in Blade Runner 2049). Use them to link ideas or eras. A weak match feels forced.
- **Graphic match:** the same position or shape in frame across the cut (circle to circle, window to screen). Eye-trace: keep the point of interest in the same screen quadrant so the eye doesn't have to search.
- **Motion match / cutting on action:** cut during a movement so it continues across the cut. The best frame is the "hang" between the wind-up and the action. Start the motion in shot A and finish it in shot B, cutting 1–3f into the motion. Camera pans, zooms and light flares also work as cut points.
- Generated footage often lacks matched coverage. A good substitute is matching on direction of motion, brightness (cutting dark to dark), or a light flash.

## 7. Holds, breathing room and restraint (emotional or painful songs)
- Hold longer than feels comfortable after a heavy line: 2–4 s or more with no new information. That is where the viewer feels it.
- Use fewer cuts. Avoid illustrating every word. Let the vocal carry the meaning and keep the picture still or slow (ultra-slow push-ins).
- Use the L-cut here: the image of the painful moment lingers while the music moves on, or the line arrives over an unrelated, quiet image.
- Silence or drops in the music are chances for stillness or black, not for flashy cuts.
- Restraint means saving your strongest image and your one exact sync hit for the emotional peak.

## 8. How sections are usually treated
- **Intro:** establish the world, mood and palette. Slow, often the longest holds, and possibly a fade from black.
- **Verse:** narrative and detail, with medium to long holds. It's where the "story" footage goes and where loose, off-beat cuts belong.
- **Pre-chorus:** tension. Accelerate the cut rate, tighten framing, add anticipation (cut slightly early).
- **Chorus:** the payoff and the recurring motif. Faster cutting, brighter or wider images, the most on-beat cuts. Repeat chorus imagery with variation each time (the same location escalated) so it works like a visual hook.
- **Bridge / middle 8:** contrast. Change location, colour, tempo of the edit or point of view. Often the most abstract or most intimate shot, with one long take or dissolves.
- **Final chorus / outro:** the biggest version of the motif, then decelerate. End on a hold, a fade to black, or a hard cut to black on the last hit.

## 9. Transitions: when to use each
- **Hard (straight) cut:** the default for almost everything. It implies continuity and attention moving on.
- **Dissolve:** time passing, memory, or two ideas linked. Use it in reflective sections or bridges. A short dissolve (about 12f) is a link; a long one (1–2 s) is a meditation. Avoid it mid-energy, because it softens the pace.
- **Fade or dip to black:** a chapter break or strong pause. Use it at section changes in slow songs, at the very end, or after a painful line. A full fade feels final and kills momentum mid-song. A dip (out and in) is a softer break.
- **Dip or flash to white:** impact, a flash of memory, or an energy reset. It reads as a cliché if overused (the light-flash-effects skill fits here).
- **Smash cut:** abrupt contrast from quiet to loud, calm to chaos, or a tension release, or for comedy. In music it lands on a drop or the first hit of a chorus after a breakdown.
- **Whip or hidden transitions:** energy and seamlessness. They distract if used as a trick.

## 10. Lyric literalism vs counterpoint
- **Literal:** the image shows what is sung. Clear, but quickly corny if done line by line. Use it sparingly for key words, and loosen it in time (a bridge, so you hear it and see it a beat or a bar later).
- **Counterpoint:** the image contradicts or complicates the lyric (a happy melody over a bleak image, or a sad line over everyday banality). It creates irony and depth, and it suits painful songs where the literal image would be too on-the-nose.
- **Parallel or associative:** the image shares the mood, not the content. That's the middle ground most professional videos use.
- A useful mix: about 20% literal anchors on hook words, the rest associative or counterpoint, with a narrative thread running across sections.

## 11. Default rules for a new video (loose, human sync)
1. Plan cuts on phrase or section boundaries, then nudge each one by -6 to +6f for feel. Don't snap to beats by default.
2. Allow 2–3 exact hits per song, on the biggest energy jumps.
3. Let lyric illustrations bridge: the image arrives 0.5–2 beats after the word (lag) for reflective lines, or 2–6f before the hit for anticipation.
4. Prefer long holds. Accelerate only where the music clearly demands it.
5. Measure a finished reference video the user likes (ffmpeg scene detection at threshold ~0.12, plus librosa beats and onsets) and copy its habits: cut grid, offset spread, number of exact hits.

## Sources
- Walter Murch, "The Rule of Six" (excerpt, In the Blink of an Eye): http://www.bbcdcomdes.weebly.com/uploads/1/1/8/6/11866691/murch_theruleofsix.pdf
- Video&Filmmaker, Murch's Rule of 6: http://videoandfilmmaker.com/wp/tutorials/film-editing-walter-murchs-rule-6/
- Barry Salt, "Reaction Time: How To Edit Movies": http://www.starword.com/Articles/ReactionTime.pdf
- Barry Salt, "How Top Editors Cut Dialogue Scenes": https://ochre.lib.uchicago.edu/ochre?load=&uuid=b3c2546c-f0d8-473f-a012-531171718682
- Adobe, L and J cuts: https://www.adobe.com/creativecloud/video/post-production/cuts-in-film/l-and-j-cut.html
- Epidemic Sound, J-cuts vs L-cuts: https://epidemic.royalseotools.com/blog/j-cuts-and-l-cuts/
- iart-ai beat-sync editing techniques: https://github.com/iart-ai/motion-design-skills/blob/main/skills/beat-sync-editing/references/editing-techniques.md
- Mineral Sound, Editing Music Videos: Timing Your Cuts: https://www.mineralsound.com/blog/timing-your-cuts
- Edit Lounge, Cut To The Beat: https://editlounge.com/post-production/sound-design/cut-to-the-beat/
- Sound On Sound, Video Editing: Music Promos: https://www.soundonsound.com/techniques/video-editing-music-promos
- MediaScaleUp, Motion and Pacing in the Edit: https://mediascaleup.com/post/motion-and-pacing-in-the-edit-what-actually-works-video
- MediaScaleUp, Transitions and Scene Changes: https://mediascaleup.com/post/transitions-and-scene-changes-what-actually-works-motion
- r/editors, don't edit to the beat just because: https://www.reddit.com/r/editors/comments/mbh7cn/quick_tip_to_all_green_editors_here_dont_edit_to/
- Adobe, Cuts in film (match cut, smash cut): https://www.adobe.com/creativecloud/video/post-production/cuts-in-film.html
- Adobe, Video transitions: https://www.adobe.com/creativecloud/video/post-production/transitions.html
- NYFA, How To Use Dissolves: https://www.nyfa.edu/student-resources/use-dissolves/
- Morphic, Transition glossary: https://morphic.com/ai-glossary/Transition
