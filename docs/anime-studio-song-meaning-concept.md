# Song meaning → concept (feeling first, not literal)

Core rule: the lyric is what the song says; the video shows what it feels like. Images rhyme with the words; they don't repeat them.

## 0. Ask when the meaning is unclear
- Ask when the core sentence has two readings that would make different videos, when you'd be inventing a backstory (who left, who died), or when the ending's tone is unclear.
- At most 3 questions, each with a default ("I'll assume X unless you say otherwise"). Keep working on the defaults meanwhile; block only on sensitive content (self-harm, abuse) or real people.
- Don't ask about purely visual choices that serve the same feeling: pick one and flag it.

## 1. Song-meaning brief (half a page)
- Listen first: 3 feeling words per section from the analysis (energy, peaks, silences) before reading the lyrics.
- Surface topic vs real subject. Emotional core in one sentence: "about ___, feels like ___".
- Point of view: who speaks, to whom, from when. What is NOT said (where images live).
- Style prompt: its theme words are a real meaning source; its arrangement claims are not.
- The song's own governing metaphor is "spent" (§5).
- **Element meanings:** list every recurring element (props, animals, characters, places) with its meaning and check none contradicts the core (a companion shown early undercuts a song about loneliness; let it appear late, as the resolution). An element with no meaning gets cut.

## 2. Feeling map per section
`section | frames | measured energy | feeling word | what changes vs previous`. Mark the 2–4 moments that must land hardest.

## 3. One backbone world, recurring locations
- ONE concrete world as the spine: the human counterpart of the metaphor, not the metaphor itself (a song about deep-sea fish → a winter city at night).
- Inside it, **4–6 recurring locations** before listing clips. Every clip is a return to one of them; at most about 3 one-off scenes per song.
- Each return shows a visible change (light, weather, objects, time of day) along a motif arc. Reuse generated shots re-graded or re-framed (mark them R). One reference still per location (and per character) for every return.
- Recurring animals or props belong to a location and can travel between locations to link them without explanation (mugs, a dog: flat → cabin).
- Make sound-only events visible: a knock, a ring, a click has to read with the sound off (the phone visibly buzzes, a lamp visibly switches on, a torch beam shows under the door).
- For an anime-style video: a small cast with fixed character blocks and model sheets (anime-studio-grok-imagine-usage).

## 4. Modes and ratios
| Mode | Meaning | Default share |
|---|---|---|
| Literal (L) | shows what the lyric names | 10–20%, max |
| Implied (I) | human trace or aftermath, cause off-screen | 35–45% |
| Symbolic (S) | place, weather or object standing for the state | 25–40% |
| Counterpoint (C) | contradicts words or music | 5–15%, max 1 per section |
Flex by song: story or confessional songs go 45–50% implied, ~25% symbolic; metaphor-heavy songs use LESS symbolic (symbols on symbols go vague) and push implied to ~45%; anthemic or dance songs tolerate more literal and counterpoint. By section: verses lean implied, choruses symbolic, bridges and breaks symbolic or abstract, quiet passages implied, the final chorus is where literal pays off. By genre: slow, ambient or drill songs support long symbolic holds; up-tempo pop needs concrete, readable images per cut.

## 5. Literal rules
- Cap the song's own metaphor world at about 30% of clips; save it for peaks, the lyric turn, the last peak.
- No literal shots in the first 20% of the song or the first chorus. Never two literal clips in a row.
- Literal earns its place only on the biggest peak or turn, a late reveal that re-reads earlier shots, or a loaded object.

## 6. Arty-vague guards
- Every symbolic shot names a concrete place, object or time ("24-hour laundromat at 3 a.m., drums turning" passes; "darkness and light" fails).
- It stays in the backbone world or carries a motif; never free-floating. At most 2 symbolic clips in a row, then an implied or literal clip re-grounds the story. Pure abstract textures ≤ ~10%.
- Every symbol must read with the sound off; if it only works with the line playing, it's a rebus.

## 7. Motifs (2–3)
One object, one place or element, optionally one gesture. Each changes state over 3–5 appearances (neutral → threatened or lost → transformed). The last appearance re-reads an earlier shot, best when it coincides with the last literal reveal. Each motif ≤ 40% of clips, and not in adjacent clips unless as a deliberate match cut. Light events made in post can carry a motif arc (a window lit alone → answered → in sync).

## 8. Generate, tag, lint
- ≥ 3 candidates per section using ≥ 3 techniques (feeling → sensation → place, the weather of it, the object left behind, scale shift, opposite emotion, the unsaid scene, an ordinary-life version of the metaphor, sound → image, a random-domain hop, POV swap).
- Keep the cut grid from song analysis and editing craft; change content only.
- Tag every clip: mode, feeling word, motif state, technique, why it fits the FEELING.
- Lint: if more than 1 in 5 clips is justified only by "the lyric says X", rework. Noun test: flag prompts that contain a noun from their own lyric line. No image type more than 3 times. At least 2 clips leave a question open. Mute test: the list alone tells an arc.
- Breaking a rule on purpose is fine once or twice per video (a literal shot in the first chorus, a fourth one-off scene, a long abstract hold); say which rule and why.
- Then go to review or build straight through (anime-studio-music-video-workflow, intake).

## 9. Constraints
- Ask the user about faces and people. If they want none, use backs, silhouettes, hands, distant figures and aftermath (the empty flat after the party). No crowds by default. If people are wanted, back or silhouette views keep generations consistent.

## 10. Lessons
- Illustrating the song's own metaphor line by line (the creature the song names, shown again and again) read as too literal. Fix: a human backbone world, the metaphor only at peaks, motifs with states.
- A plan of about 15 disconnected places was rejected; 5 recurring locations plus 1 one-off, with props travelling between them, worked.
- A companion animal shown early contradicted a song about loneliness (see element meanings).

## Reference: approaches, case studies, draft method


Why this exists: a video that illustrates the lyrics line by line ("pressure" -> vignette, "jewels" -> sparks,
"flashlight" -> beam) reads as a slideshow. Videos that work choose images by FEELING: a figure walking alone in
rain (loneliness), an empty playground at night (solitude, implied loss, never stated), and a literal image only
where literal is strongest. Read this before drafting any clip plan.

---------------------------------------------------------------------------------------------------
## 1. Taxonomy of music-video approaches (and when each fits)

| Approach | What it is | Fits when | Fit for generated footage |
|---|---|---|---|
| Performance | Artist/band singing or playing | Artist identity, live energy, intimate ballad (one close-up) | Poor: needs faces. Substitute: instruments, hands-free objects, speakers, light pulsing with the beat |
| Narrative | A story with characters that tracks the song | Lyrics already tell a story, or the song needs a "why" | Limited: characters without faces (backs, silhouettes, distance) can carry it |
| Parallel story | A different story that runs alongside the song and shares its emotion | Lyrics are abstract/confessional; you want depth without repeating words | Good, via objects/places that change over time |
| Conceptual / abstract | One idea or visual rule executed rigorously (a technique, a constraint) | Electronic, ambient, instrumental, stream-of-consciousness songs | Excellent |
| Mood / tone poem | Images chosen for atmosphere, no plot | Slow, atmospheric, melancholic songs; long instrumentals | Excellent; a strong default for generated footage |
| Symbolic / metaphorical | Images that stand for the subject (decay = mortality) | Song is about something hard to show or too painful to show | Excellent |
| Counterpoint / irony | Image contradicts the surface of the song (joy over horror, calm over chaos) | Song has a hidden second layer, or you want unease | Good in small doses; one clip can carry it |
| Literal | Picture what the words say | Concrete, strong nouns where the literal object is itself charged (a phone chat in a song about messages) | Use sparingly, as anchors |
| Lyric video | Words on screen as the visual | Release/lyric-forward songs, rap with dense wordplay | Separate deliverable, not the main video |

Most great videos MIX: a dominant mode (e.g. tone poem) plus a few literal anchors plus one counterpoint beat.

---------------------------------------------------------------------------------------------------
## 2. From song meaning to imagery: the director's toolbox

1. Emotional core first. Write one sentence of what the listener should FEEL (not what the song says).
   Lyrics are the surface; the image should match the core, not the surface.
2. Objective correlative (T. S. Eliot, "Hamlet and His Problems", 1919): "a set of objects, a situation, a chain of
   events which shall be the formula of that particular emotion; such that when the external facts ... are given,
   the emotion is immediately evoked." -> For each section ask: what OBJECTS or SITUATION would make a stranger
   feel this without hearing the song? Sources: https://tseliot.com/prose/hamlet , https://www.britannica.com/art/objective-correlative
3. Metonymy and synecdoche. Show a part, a trace or the aftermath instead of the thing: the untouched second cup,
   the coat still on the chair, the swing still moving, the unread-message tick. The absence implies the event.
4. Parallel narrative. Tell a different, simpler story with the same emotional curve (e.g. a rain walk and an empty
   playground instead of the group chat the lyric describes). The viewer joins the dots; that participation is what makes it land.
5. Recurring motifs with an arc. Pick 2-3 motifs and CHANGE them over the song (a light that dims, a room that
   empties, a puddle that freezes). Repetition creates meaning; the change creates story.
6. Colour, light and weather as emotion. Rain = grief/isolation; fog = confusion; snow = numb stillness; dusk =
   ending; cold blue/teal = detachment; one warm accent = memory or hope. Let the grade carry the arc.
7. Places that FEEL like the emotion. Liminal spaces (empty corridors, car parks, waiting rooms, closed pools,
   motel hallways), empty rooms, playgrounds at night, deserted stations, dead malls, a lit window seen from outside.
8. Implication and withholding. Never show the event; never explain. Jamie Thraves still refuses to reveal what the
   man says in Radiohead's "Just" because revealing it "would destroy the magic". Leave one question open.
9. Literal as accent, not grammar. Literal works where the literal object is itself loaded (the phone in a song about messages,
   the decaying museum in Cash's "Hurt"). Use it at 1-3 key moments, not every line.
10. Image vs lyric timing: do not cut on nouns. Cut on musical structure (bars, sections, energy changes) and let
    imagery drift a little off the words; matching every noun reads as a slideshow.

---------------------------------------------------------------------------------------------------
## 3. Case studies (verified 2026-10-20; URLs are sources)

1. Massive Attack ft. Elizabeth Fraser - "Teardrop" (1998), dir. Walter Stern. SYMBOLIC. A latex/animatronic
   foetus mouths the song in the womb. Nothing in the lyrics says "foetus"; the image carries the song's fragility,
   love and vulnerability. Band: "more or less a celebration of life ... the idea came well after the song".
   https://en.wikipedia.org/wiki/Teardrop_(Massive_Attack_song) ; https://909originals.com/2023/04/27/5-things-you-might-not-have-known-about-massive-attacks-teardrop/
2. Radiohead - "Street Spirit (Fade Out)" (1996), dir. Jonathan Glazer. MOOD/CONCEPTUAL. B&W night trailer park,
   ultra-slow-motion (300-500 fps) mixed with normal speed in one frame. Yorke wanted "like a dream ... nobody really
   getting anywhere"; Glazer: "the weight of a dream". The technique IS the feeling of entrapment and fading.
   https://en.wikipedia.org/wiki/Street_Spirit_(Fade_Out) ; https://www.citizeninsane.eu/videos/02/streetspirit.html
3. Radiohead - "Just" (1995), dir. Jamie Thraves. PARALLEL STORY + WITHHOLDING. A man lies on a pavement; a crowd
   gathers; he tells them why, and they all lie down. The subtitle cuts out. The song's sneer becomes contagious dread.
   https://www.rollingstone.com/music/music-features/radiohead-the-bends-just-video-965941/
4. Johnny Cash - "Hurt" (2003), dir. Mark Romanek. LITERAL+SYMBOLIC. Shot at Cash's home and the abandoned, flood-
   damaged House of Cash museum; the decaying memorabilia became a metaphor for his declining health, intercut with
   archive footage of his youth. A PLACE carries mortality. Directly reproducible with no people (derelict rooms of
   one person's past). https://www.rollingstone.com/music/music-news/johnny-cash-makes-em-hurt-184516/ ;
   https://www.alley61.com/landmarks/house-of-cash-johnny-cashs-museum-and-headquarters
5. Childish Gambino - "This Is America" (2018), dir. Hiro Murai. COUNTERPOINT. Joyful dancing in the foreground,
   violence and chaos in the background; the split of attention is the message.
   https://variety.com/2018/tv/features/atlanta-season-2-finale-this-is-america-hiro-murai-director-interview-1202806049/
6. Sia - "Chandelier" (2014), dir. Sia & Daniel Askill. SYMBOLIC/PERFORMANCE-BY-PROXY. A child dancer (Maddie
   Ziegler) moves manically through a derelict empty apartment; no alcohol is shown, yet it reads as addiction and the
   morning after. The EMPTY, DIRTY ROOM does half the work. https://www.billboard.com/music/music-news/sia-chandelier-video-dance-moms-maddie-ziegler-6077552/ ;
   https://www.bustle.com/articles/23600-sias-chandelier-music-video-is-a-must-see-visual-depiction-of-addiction-video
7. Kendrick Lamar - "Alright" (2015), dir. Colin Tilley & The Little Homies. SYMBOLIC (hip-hop). B&W; Lamar floats
   through the city "Superman-like", spreading positivity through chaos, and is shot from a lamppost. Hope-under-threat
   as flight. https://pitchfork.com/news/60249-kendrick-lamars-alright-video-detailed-by-director-colin-tilley/
8. Hozier - "Take Me to Church" (2013), dir. Brendan Canty & Conal Thomson (Feel Good Lost, ~EUR 1,500). PARALLEL STORY.
   The song is about sexuality vs religious institutions; the video tells a separate story of a gay couple attacked
   by a mob, pointing at Russia's anti-LGBT climate. https://en.wikipedia.org/wiki/Take_Me_to_Church_(Hozier_song) ;
   https://www.cbc.ca/arts/q/hozier-on-the-legacy-of-take-me-to-church-as-a-rallying-cry-for-activists-around-the-world-1.6985003
9. Sinead O'Connor - "Nothing Compares 2 U" (1990), dir. John Maybury. PERFORMANCE (the literal extreme). A single
   close-up plus mournful walks through Paris parks; her real tears on the "Mama" line made the close-up the core.
   Lesson: when the source has one overwhelming element, stop adding. https://www.euronews.com/culture/2023/07/27/the-story-behind-sinead-oconnors-nothing-compares-2-u ;
   https://stereogum.com/2160540/the-number-ones-sinead-oconnors-nothing-compares-2-u/columns/the-number-ones
10. Billie Eilish - "when the party's over" (2018), dir. Carlos Lopez Estrada. SYMBOLIC, one image. A white room, she
    drinks a black liquid and black tears run. One visual metaphor, held, no cutting around it.
    https://www.nme.com/blogs/nme-radar/billie-eilish-when-the-partys-over-video-meaning-lyrics-2467555
11. Bon Iver - "Holocene" (2011), dir. Nabil (Elderkin). TONE POEM / LANDSCAPE. A boy alone in vast Icelandic lava
    fields, black beaches and glacier lagoons; scale shows "I was not magnificent". Landscape dwarfing a small figure
    = insignificance and peace. Very reproducible with AI (tiny distant figure, no face).
    https://www.billboard.com/music/music-news/bon-ivers-icelandic-stunner-watch-the-holocene-video-467857/ ;
    https://grapevine.is/news/2017/07/14/where-was-it-shot-bon-iver-holocene/
12. Jon Hopkins - "Emerald Rush" (2018), dir. Robert Hunter & Elliot Dear. ABSTRACT (electronic). Hand-drawn animation
    merged with close-up low-tech chemistry footage processed to look like nebulae; glowing, cave-and-crystal mood.
    Shows that texture and macro processes can carry an electronic track. https://www.itsnicethat.com/articles/elliot-dear-robert-hunter-jon-hopkins-emerald-rush-music-video-animation-070318
13. Tool - "Schism" (2001), dir. Adam Jones. SYMBOLIC (metal). Stop-motion figures pulled apart and fused; the
    relationship breakdown is shown as bodies/objects fracturing and rejoining. https://www.youtube.com/watch?v=MM62wjLrgmA ;
    https://metalheadzone.com/tools-schism-explained/ (fan interpretation)
14. Frank Ocean - "Nikes" (2016), dir. Tyrone Lebon. STREAM-OF-CONSCIOUSNESS MOOD (R&B). Non-linear collage: glitter,
    cars, cherry blossoms, tributes to A$AP Yams, Pimp C, Trayvon Martin. Memory and grief as fragments.
    https://www.thefader.com/2016/08/20/meet-tyrone-lebon-frank-ocean-nikes-director ; https://www.npr.org/2016/12/20/506160522/frank-ocean-nikes
15. Sigur Ros - "Hoppipolla" (2005). COUNTERPOINT/PARALLEL. Elderly friends jumping in puddles and pranking like
    children; joy and mortality at once, never stated. https://en.wikipedia.org/wiki/Hopp%C3%ADpolla
16. Literal that works: Bob Dylan - "Subterranean Homesick Blues" (1965, D. A. Pennebaker's "Dont Look Back").
    Dylan flips cue cards of the lyrics: the lyric-video ancestor, literal by design and still iconic.
    https://en.wikipedia.org/wiki/Subterranean_Homesick_Blues
(Burial-style ambient visuals: Burial has few official videos; fan "ambient" uploads use rainy night London,
sodium lights, wet buses, empty estates. The aesthetic is a useful template for night/rain/urban-loneliness songs,
but treat it as a genre texture, not a sourced case.)

Patterns across these: one dominant idea held long (Teardrop, Eilish, O'Connor); a PLACE as emotion (Hurt,
Chandelier, Street Spirit, Holocene); a parallel story with the same emotional curve (Just, Hozier, Hoppipolla);
counterpoint (This Is America); technique as feeling (Street Spirit slow-mo). Almost none illustrate lines.

---------------------------------------------------------------------------------------------------
## 4. What survives generated-footage limits (when faces must be avoided)

Works well:
- Landscapes and scale (Holocene without the boy, or with a tiny distant back-figure).
- Empty or abandoned places (Hurt's museum, Chandelier's flat, an empty playground): liminal spaces, corridors, pools,
  laundromats at 3 a.m., bus shelters, parked cars with rain on the windshield.
- Implied presence: coat on a chair, two cups (one untouched), an unmade bed with one side made, shoes by the door,
  a light left on, a child's swing still moving, footprints filling with rain, a phone face-down lighting up.
- Weather and light as the arc: rain -> fog -> clearing; dusk -> night -> grey dawn; a single warm window.
- Macro detail and texture (Emerald Rush): drops, ink in water, frost forming, dust in a light beam.
- Backs, silhouettes, hands, distant figures (no faces), e.g. a lone walker in the rain.
- Technique as feeling: slow motion, long static holds, speed ramps, reverse, one continuous drift.
Weak or risky: performance, close-up emotion, dialogue, crowd scenes, anything needing an expression or anatomy
close-ups (the model produces uncanny faces/cartoon creatures); counted or timed events (do those in post).

---------------------------------------------------------------------------------------------------
## 5. Draft method (lyrics + style prompt -> clips)

Step 0 - Ask if unsure. If the topic or point of view is ambiguous, send the user the brief (step 1) and ASK before any
planning. Cheap question, expensive rework.

Step 1 - Song-meaning brief (half a page):
- Topic (surface): what the lyrics are literally about.
- Real subject (what it is actually about; e.g. a song about deep-sea fish = depression, acceptance, finding beauty in it).
- Emotional core: one sentence, a feeling, not a summary ("numb peace after giving up on rescue").
- Arc: how the feeling changes start -> end (e.g. dread -> resignation -> strange tenderness).
- Point of view: who is speaking, to whom, from when (after the event? during?).
- Implied / unsaid: what the song avoids naming (cause of the grief, who left, who died). This is where images live.
- Style prompt: use only for mood/genre/texture words. Its arrangement claims are unreliable (song generators often ignore them).
- Lyric metaphors already used by the song: note them and AVOID illustrating them directly; they are "spent".
  (If the song already names an image, e.g. "deep-sea fish", showing that fish adds nothing.)

Step 2 - Feeling map per section (from the audio analysis timeline):
section | time/frames | energy (measured) | feeling word | what changes vs previous section.

Step 3 - Image families. For the brief, brainstorm 4 families (3-5 ideas each):
- Literal (what the words say) - reserved for anchors.
- Implied/metonymic (absence, aftermath, traces of a person or event).
- Symbolic/parallel (a different world or story with the same emotional curve; places that feel like it).
- Counterpoint (calm where the music is loud, beauty where the words are bleak).
Pick ONE parallel world as the spine (e.g. for a deep-sea song: an empty seaside town in winter at night; a flooded
house; a night swimming pool) rather than the song's own metaphor.

Step 4 - Ratio and anchors. Default literal : implied : symbolic : counterpoint ~ 10-20% : 35% : 35-45% : 5-10%.
Choose 1-3 literal anchors where the literal image is itself loaded (a phone in a song about messages), ideally on the hook or a
structural peak. Never literal on consecutive clips.

Step 5 - Motifs and their arc. Choose 2-3 motifs that recur in at least 3 sections and change state (light on ->
flicker -> off; water rising; a window lit -> dark -> lit). Write each motif's state per section.

Step 6 - Clips. Only now assign images to the timeline: cut on musical structure, hold longer than feels safe in
slow songs, let one image cover several lines. Per clip record: family (L/I/S/C), motif state, why it fits the
FEELING (not which word it matches). Lint the plan: if more than ~1 in 5 clips is justified by "the lyric says X",
it is too literal; rework.

Step 7 - Review. Present brief + feeling map + spine + clip table (with family tags) to the user for
alternatives before generating (unless the user chose to build without review).

Quick self-test for any clip: "Would this image make a stranger with the sound off feel the section's word?"
If it only makes sense because of the lyric, it is illustration, not imagery.
