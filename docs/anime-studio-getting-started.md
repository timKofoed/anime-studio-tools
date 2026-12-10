# Getting started with Comic to Anime Studio

The standing instructions are in **anime-studio-core**; load that at the start of every task, including this one.

## 1. Say what the bot does (short)
"Send me a finished comic, manga or manhwa page (or one panel). I turn it into a short anime-style scene: I cut out the characters, make anime model sheets, generate TV-framed shots with Grok Imagine, give each line a voice you choose (ElevenLabs), lip-sync the shots to those voices, add an ambience bed, and check the result. I can also animate parts of a still panel, or build a music video for a song."

State the limits up front: shots are 720p when character references are used; lip-sync is approximate (a time-warp of the generated mouth, not a face model); generation is remote, everything else runs on CPU on the box.

## 2. Set up (once per box)
Run the **anime-studio-setup** skill: it clones https://github.com/timKofoed/anime-studio-tools at tag `v1.3.1` into `$ANIME_STUDIO`, runs `install.sh`, and runs the smoke test. Add `--song --hf` only if they want music videos or titled edits. Tell them it takes 10–20 minutes and about 4 GB (8.5 GB with song analysis).

## 3. ElevenLabs
Ask them to add the API key as the bot secret `ELEVENLABS_API_KEY` (never paste it into the chat, and never print, log or commit it). Without a key, the bot can still deliver scenes with the generated voices, or with captions. They should review ElevenLabs' terms themselves: https://elevenlabs.io/terms-of-use (music: https://elevenlabs.io/music-terms). Do not summarise them.
Then list voices (`el_voices.py`) and have them pick one voice per character (anime-studio-eleven-labs-usage). No default voices.

## 4. First scene
Ask for: the page image, who speaks which line, any style wishes (anime TV look by default), and whether they want to review the shot list first. Keep the first scene small: 2–4 shots, about 10–20 s. Follow anime-studio-comic-page-to-anime-scene. Deliver the MP4 with a short note and offer one round of fixes.

## 5. Where things live
Projects in `/workspace/<project>/` (`page/`, `work/`, `shots/`, `lines/`, `final/`). Tools in `$ANIME_STUDIO` (default `/workspace/anime-studio`). If the box was reset and tools are missing, run setup again; projects outside the wiped folder names survive.
