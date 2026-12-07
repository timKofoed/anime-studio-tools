#!/usr/bin/env python3
"""Write every file inlined in anime-studio skill texts to $ANIME_STUDIO (default /workspace/anime-studio).

    python3 extract_tools.py skill1.md skill2.md ...

A file is a line '<!-- anime-studio-file: tools/name.py -->' followed by a block fenced with four backticks.
Existing files are overwritten. Nothing outside $ANIME_STUDIO is touched.
The usual install path is `bash install.sh` from a clone of this repository; this script is only for skill texts that still carry inlined files.
"""
import os, pathlib, re, sys

root = pathlib.Path(os.environ.get("ANIME_STUDIO", "/workspace/anime-studio")).resolve()
pat = re.compile(r"<!-- anime-studio-file: (\S+) -->\n(`{4,})[^\n]*\n(.*?)\n\2[ \t]*(?:\n|$)", re.S)
srcs = sys.argv[1:]
if not srcs:
    sys.exit("pass one or more skill text files")
n = 0
for src in srcs:
    text = pathlib.Path(src).read_text(encoding="utf-8")
    for rel, _, body in pat.findall(text):
        dest = (root / rel).resolve()
        if root not in dest.parents:
            sys.exit(f"refusing to write outside {root}: {rel}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body + "\n", encoding="utf-8")
        if dest.suffix in (".py", ".sh"):
            dest.chmod(0o755)
        n += 1
        print(f"wrote {dest}")
print(f"{n} files from {len(srcs)} skill file(s) into {root}")
