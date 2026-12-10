# Still-image compositing from part tables

1. Read the design spec first: canvas size, coordinate origin, z-order, scaling rules (NEAREST for pixel art, never smooth), fonts.
2. Script it with Pillow + numpy (`$ANIME_STUDIO/envs/core/bin/python`), data-driven from the spec tables, one compose script that regenerates every page so a correction is a re-run. Draw parts in ascending z, ties in table order. RGBA layers and `alpha_composite` (never paste without the mask); keep intermediate assets.
3. Text: render at the page size and check the glyphs. Test every special character (arrows, dashes, accents) against the font's cmap and fall back to another font for missing ones. Pixel fonts with ligatures need `layout_engine=ImageFont.Layout.BASIC`. Measure width per character when fonts are mixed. Use fonts whose licence allows commercial use (e.g. SIL OFL from Google Fonts) and note them.
4. Check every page: any provided checker (size, not blank, colour sample points), then LOOK at each page at reduced size.
5. Look for duplicated text (a logo that already contains the name), stray icons, empty regions, clipped or overlapping text, missing-glyph boxes, wrong scale.
6. Report: output paths, improvised parts, spec ambiguities (never silently deviate), weak assets. Only write where told (the pages folder, your own scratch); no git operations in other projects' repos; keep your own compose script as a separate file unless told to replace theirs.
