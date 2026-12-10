#!/usr/bin/env python3
"""Check that the installed Anime Studio tools, the Comic to Anime Studio skill
bundle and the local pointer skills agree. Prints one line per drift item and
exits 1 if anything drifted (0 if clean, 2 on bad usage).

Checks
  (a) checkout  - $ANIME_STUDIO is a git checkout on a release tag, has no local
                  edits to tracked files, is not behind the latest release tag
                  (git ls-remote; skip with --no-remote), matches the tag pinned
                  in the bundle's anime-studio-setup skill, and its tools/,
                  examples/, reference/, docs/ and docs/recipes/ equal what the
                  bundle would sync (authoring/sync_tools_repo.sh + export_docs.py).
  (b) local     - the umbrella skill exists in the local skills folder, and every
                  anime-related local skill is a pointer: no scripts/ folder, no
                  copy of any checkout tool, names its bundle skill, references
                  the checkout ($ANIME_STUDIO or its path) and has no stale
                  .../workflows/<skill>/scripts/ paths.

Examples
  check_skill_drift.py --bundle "/path/to/grokbots/Comic to Anime Studio"
  check_skill_drift.py --fetch-bundle            # sparse-clones grokbots main into a temp dir
  check_skill_drift.py --no-local --no-remote --bundle B   # checkout vs bundle only
  check_skill_drift.py --json drift.json --quiet

Output lines start with DRIFT, OK, SKIP or INFO. Only DRIFT lines count.

Install-pin versions: the file comparison ignores install-pin version strings
(`--branch vX.Y`, `refs/tags/vX.Y.tar.gz`, the `anime-studio-tools-X.Y` tarball
folder, "Pin the `vX.Y` tag", "at tag `vX.Y`", "check out vX.Y"), because a tag
cannot contain docs that name itself. Such files get an INFO line. The pin is
checked separately: the bundle's pinned tag must equal the checkout's tag.
`--self-check` tests this.
Standard library only; runs with any python3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_REPO_URL = "https://github.com/timKofoed/anime-studio-tools"
DEFAULT_BUNDLE_GIT = "https://github.com/timKofoed/grokbots"
BUNDLE_DIR_NAME = "Comic to Anime Studio"
UMBRELLA = "anime-studio-tools"
# local pointer skill -> bundle skill it points to
DEFAULT_MAP = {
    "editing-craft": "anime-studio-editing-craft",
    "eleven-labs-usage": "anime-studio-eleven-labs-usage",
    "generated-footage": "anime-studio-generated-footage",
    "hyperframes-assembly": "anime-studio-hyperframes-assembly",
    "light-flash-effects": "anime-studio-light-flash-effects",
    "music-video-workflow": "anime-studio-music-video-workflow",
    "phone-screen-composites": "anime-studio-phone-screen-composites",
    "song-analysis": "anime-studio-song-analysis",
    "song-meaning-concept": "anime-studio-song-meaning-concept",
    "still-image-compositing": "anime-studio-still-image-compositing",
    "timeline-assembly": "anime-studio-timeline-assembly",
    "ultra-slow-camera-moves": "anime-studio-ultra-slow-camera-moves",
}
FRONTMATTER = re.compile(r"\A---\n(.*?)\n---\n?", re.S)
TAG_RE = re.compile(r"^v(\d+)\.(\d+)(?:\.(\d+))?$")


class Report:
    def __init__(self, quiet: bool):
        self.quiet = quiet
        self.items: list[dict] = []

    def add(self, kind: str, area: str, msg: str, path: str = "") -> None:
        self.items.append({"kind": kind, "area": area, "message": msg, "path": path})
        if kind == "DRIFT" or not self.quiet:
            print(f"{kind:5} [{area}] {msg}" + (f"  ({path})" if path else ""))

    def drift(self, area, msg, path=""): self.add("DRIFT", area, msg, path)
    def ok(self, area, msg, path=""): self.add("OK", area, msg, path)
    def skip(self, area, msg, path=""): self.add("SKIP", area, msg, path)
    def info(self, area, msg, path=""): self.add("INFO", area, msg, path)

    @property
    def n_drift(self) -> int:
        return sum(1 for i in self.items if i["kind"] == "DRIFT")


def git(repo: Path, *args: str) -> tuple[int, str]:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    return p.returncode, (p.stdout or p.stderr).rstrip()


def tag_key(tag: str):
    m = TAG_RE.match(tag)
    return tuple(int(x or 0) for x in m.groups()) if m else None


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def skill_prose(folder: Path) -> str:
    """Same output as authoring/export_docs.py: body without frontmatter + references/*.md."""
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    m = FRONTMATTER.match(text)
    body = text[m.end():].strip() if m else text.strip()
    refs_dir = folder / "references"
    refs = [r.read_text(encoding="utf-8").rstrip() for r in sorted(refs_dir.glob("*.md"))] if refs_dir.is_dir() else []
    if refs:
        body = body + "\n\n" + "\n\n".join(refs)
    return body + "\n"


def expected_files(bundle: Path) -> dict[str, bytes | Path]:
    """Map of checkout-relative path -> bundle source (Path) or generated bytes."""
    exp: dict[str, bytes | Path] = {}
    skills = bundle / "skills"
    for f in sorted(skills.glob("anime-studio-*/scripts/*")):
        if f.is_file():
            exp[f"tools/{f.name}"] = f
    for f in sorted(skills.glob("anime-studio-*/examples/*")):
        if f.is_file():
            exp[f"examples/{f.name}"] = f
    for name in ("hyperframes-package.json", "hyperframes-package-lock.json"):
        if (bundle / "reference" / name).is_file():
            exp[f"reference/{name}"] = bundle / "reference" / name
    for r in sorted((bundle / "recipes").glob("*.md")):
        exp[f"docs/recipes/{r.name}"] = r
    for sk in sorted(skills.glob("*/SKILL.md")):
        exp[f"docs/{sk.parent.name}.md"] = skill_prose(sk.parent).encode("utf-8")
    return exp


# Install-pin version strings. A release tag can never contain docs that name
# that same tag, so the bundle and the tagged checkout may differ only in these.
# They are ignored in the file comparison; the pin itself is checked separately
# (bundle pin == checkout tag).
VER = rb"v\d+\.\d+(?:\.\d+)?"
# Each pattern has exactly one capturing group for the version.
PIN_PATTERNS = [
    rb"--branch[ =](" + VER + rb")",                                     # git clone --branch v1.3
    rb"archive/refs/tags/(" + VER + rb")\.tar\.gz",                      # tarball URL
    rb"anime-studio-tools-(v?\d+\.\d+(?:\.\d+)?)(?![\w.])",                      # tarball folder name
    rb"[Pp]in(?:s|ned)?(?: the)?\s+\*{0,2}`?(" + VER + rb")`?\*{0,2}\s+tag",  # Pin the `v1.3` tag
    rb"tag\s+\*{0,2}`(" + VER + rb")`",                                  # at tag `v1.3`
    rb"check ?out\s+\*{0,2}`?(" + VER + rb")(?![\w.])",                 # check out `v1.3` instead of cloning again
    rb"TOOLS_TAG=(" + VER + rb")(?![\w.])",                              # export TOOLS_TAG=v1.4
]
PIN_RES = [re.compile(p) for p in PIN_PATTERNS]


def _mask(m: re.Match) -> bytes:
    s, e = m.span(1)
    return m.group(0)[:s - m.start()] + b"vX.Y" + m.group(0)[e - m.start():]


def normalize_pins(data: bytes) -> bytes:
    if b"\0" in data:  # binary
        return data
    for r in PIN_RES:
        data = r.sub(_mask, data)
    return data


def pinned_tag(bundle: Path) -> str | None:
    setup = bundle / "skills" / "anime-studio-setup" / "SKILL.md"
    if not setup.is_file():
        return None
    t = setup.read_text(encoding="utf-8")
    m = re.search(r"--branch\s+(v\d+\.\d+(?:\.\d+)?)", t)          # older docs: literal tag
    if not m:   # newer docs set the pin once: export TOOLS_TAG=v1.4 (clone, tarball URL and folder use $TOOLS_TAG)
        m = re.search(r"^\s*(?:export\s+)?TOOLS_TAG=(v\d+\.\d+(?:\.\d+)?)\b", t, re.M)
    return m.group(1) if m else None


def check_checkout(rep: Report, co: Path, bundle: Path | None, remote: bool, repo_url: str) -> None:
    area = "checkout"
    if not co.is_dir():
        rep.drift(area, f"no checkout at {co}; install it (anime-studio-setup)")
        return
    rc, top = git(co, "rev-parse", "--show-toplevel")
    if rc != 0:
        rep.drift(area, f"{co} is not a git checkout (installed from a tarball?); cannot verify the version")
        tag = None
    else:
        rc, tag = git(co, "describe", "--tags", "--exact-match", "HEAD")
        if rc != 0:
            _, desc = git(co, "describe", "--tags", "--always")
            rep.drift(area, f"checkout is not on a release tag (at {desc})")
            tag = None
        else:
            tag = tag.strip()
            rep.ok(area, f"checkout {co} is on tag {tag}")
        rc, st = git(co, "status", "--porcelain", "--untracked-files=no")
        if st:
            for line in st.splitlines():
                rep.drift(area, f"local edit to a tracked file: {line[3:]}", line[3:])
        else:
            rep.ok(area, "no local edits to tracked files")
    if remote:
        p = subprocess.run(["git", "ls-remote", "--tags", "--refs", repo_url], capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            rep.skip(area, f"could not list release tags from {repo_url}")
        else:
            tags = [l.split("refs/tags/")[-1] for l in p.stdout.splitlines() if "refs/tags/" in l]
            tags = sorted((t for t in tags if tag_key(t)), key=tag_key)
            if tags:
                latest = tags[-1]
                if tag and tag_key(tag) and tag_key(tag) < tag_key(latest):
                    rep.drift(area, f"checkout {tag} is behind the latest release {latest}: git -C {co} fetch --tags && git -C {co} checkout {latest}, then re-run install.sh")
                elif tag:
                    rep.ok(area, f"latest release is {latest}")
                else:
                    rep.info(area, f"latest release is {latest}")
    else:
        rep.skip(area, "remote release check (--no-remote)")

    if bundle is None:
        rep.skip("bundle", "no bundle given (--bundle or --fetch-bundle); checkout-vs-bundle check skipped")
        return
    pin = pinned_tag(bundle)
    if pin is None:
        rep.drift("bundle", "cannot find the pinned tag (--branch vX.Y) in anime-studio-setup/SKILL.md")
    elif tag and pin != tag:
        rep.drift("bundle", f"bundle pins {pin} but the checkout is {tag}")
    elif tag:
        rep.ok("bundle", f"bundle pins {pin}, same as the checkout")
    exp = expected_files(bundle)
    n_same = 0
    for rel, src in exp.items():
        dst = co / rel
        if not dst.is_file():
            rep.drift("bundle", f"missing in checkout: {rel}", rel)
            continue
        data = src if isinstance(src, bytes) else src.read_bytes()
        if data == dst.read_bytes():
            n_same += 1
        elif normalize_pins(data) == normalize_pins(dst.read_bytes()):
            n_same += 1
            rep.info("bundle", f"same except install-pin version strings (ignored; pin checked separately): {rel}", rel)
        else:
            rep.drift("bundle", f"differs from bundle: {rel}", rel)
    for sub, pat in (("tools", "*"), ("examples", "*"), ("docs", "*.md"), ("docs/recipes", "*.md")):
        d = co / sub
        if not d.is_dir():
            continue
        for f in sorted(d.glob(pat)):
            rel = f"{sub}/{f.name}"
            if f.is_file() and rel not in exp and not f.name.startswith(".") and f.suffix not in (".pyc",):
                rep.drift("bundle", f"in checkout but not in bundle: {rel}", rel)
    rep.ok("bundle", f"{n_same} of {len(exp)} synced files identical")


def tool_names(co: Path) -> set[str]:
    d = co / "tools"
    return {f.name for f in d.iterdir() if f.is_file()} if d.is_dir() else set()


def check_local(rep: Report, wf: Path, co: Path, mapping: dict[str, str]) -> None:
    area = "local"
    if not wf.is_dir():
        rep.drift(area, f"local skills folder not found: {wf}")
        return
    umb = wf / UMBRELLA / "SKILL.md"
    if umb.is_file():
        t = umb.read_text(encoding="utf-8", errors="replace")
        if "$ANIME_STUDIO" in t or str(co) in t:
            rep.ok(area, f"umbrella skill {UMBRELLA} present and references the checkout")
        else:
            rep.drift(area, f"umbrella skill {UMBRELLA} does not reference $ANIME_STUDIO or {co}", str(umb))
    else:
        rep.drift(area, f"umbrella skill {UMBRELLA} missing", str(umb))
    tools = tool_names(co)
    co_refs = ("$ANIME_STUDIO", "${ANIME_STUDIO", str(co), UMBRELLA)
    # mapped skills plus any other local skill that mentions anime-studio
    slugs = dict(mapping)
    for sk in sorted(wf.glob("*/SKILL.md")):
        name = sk.parent.name
        if name in slugs or name == UMBRELLA:
            continue
        t = sk.read_text(encoding="utf-8", errors="replace")
        if "anime-studio" in t or "$ANIME_STUDIO" in t:
            slugs[name] = ""
    stale = re.compile(re.escape(str(wf)) + r"/[\w.-]+/scripts/|workflows/[\w.-]+/scripts/")
    for slug, target in sorted(slugs.items()):
        folder = wf / slug
        skill = folder / "SKILL.md"
        if not skill.is_file():
            rep.drift(area, f"{slug}: local skill missing", str(folder))
            continue
        before = rep.n_drift
        if (folder / "scripts").is_dir():
            n = sum(1 for f in (folder / "scripts").rglob("*") if f.is_file())
            rep.drift(area, f"{slug}: has a scripts/ copy ({n} files); scripts live only in the checkout", str(folder / "scripts"))
        copies = sorted({f.name for f in folder.rglob("*")
                         if f.is_file() and f.name in tools and "scripts" not in f.relative_to(folder).parts})
        if copies:
            rep.drift(area, f"{slug}: holds copies of checkout tools outside scripts/: {', '.join(copies)}", str(folder))
        if (folder / "scripts").is_dir():
            inside = sorted({f.name for f in (folder / "scripts").rglob("*") if f.is_file()})
            same = [n for n in inside if n in tools]
            if same:
                rep.info(area, f"{slug}: scripts/ duplicates {len(same)} checkout tool(s); local-only: {', '.join(n for n in inside if n not in tools) or 'none'}")
        t = skill.read_text(encoding="utf-8", errors="replace")
        if not any(r in t for r in co_refs):
            rep.drift(area, f"{slug}: SKILL.md does not reference the checkout ($ANIME_STUDIO / {co} / {UMBRELLA})", str(skill))
        if target and target not in t:
            rep.drift(area, f"{slug}: SKILL.md does not name its bundle skill {target}", str(skill))
        for m in sorted(set(stale.findall(t))):
            rep.drift(area, f"{slug}: stale script path {m}", str(skill))
        if rep.n_drift == before:
            rep.ok(area, f"{slug}: pointer OK" + (f" -> {target}" if target else ""))


def fetch_bundle(git_url: str, tmp: Path) -> Path:
    dest = tmp / "grokbots"
    cmds = [
        ["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", git_url, str(dest)],
        ["git", "-C", str(dest), "sparse-checkout", "set", BUNDLE_DIR_NAME],
    ]
    for c in cmds:
        p = subprocess.run(c, capture_output=True, text=True, timeout=600)
        if p.returncode != 0:
            raise RuntimeError(f"{' '.join(c[:3])} failed: {p.stderr.strip()[:300]}")
    return dest / BUNDLE_DIR_NAME


SELF_CHECK_SAME = [
    (b"  git -c advice.detachedHead=false clone --depth 1 --branch v1.2 https://github.com/timKofoed/anime-studio-tools \"$ANIME_STUDIO\"",
     b"  git -c advice.detachedHead=false clone --depth 1 --branch v1.3 https://github.com/timKofoed/anime-studio-tools \"$ANIME_STUDIO\""),
    (b"#   curl -fsSL https://github.com/timKofoed/anime-studio-tools/archive/refs/tags/v1.2.tar.gz | tar -xz",
     b"#   curl -fsSL https://github.com/timKofoed/anime-studio-tools/archive/refs/tags/v1.4.1.tar.gz | tar -xz"),
    (b"#   mv anime-studio-tools-1.2 \"$ANIME_STUDIO\"", b"#   mv anime-studio-tools-1.3 \"$ANIME_STUDIO\""),
    (b"Pin the `v1.2` tag. If `$ANIME_STUDIO` already has a clone, `git fetch` and check out `v1.2` instead of cloning again.",
     b"Pin the `v1.3` tag. If `$ANIME_STUDIO` already has a clone, `git fetch` and check out `v1.3` instead of cloning again."),
    (b"Pin tag **`v1.2`**.", b"Pin tag **`v1.3`**."),
    (b"it clones https://github.com/timKofoed/anime-studio-tools at tag `v1.2` into `$ANIME_STUDIO`",
     b"it clones https://github.com/timKofoed/anime-studio-tools at tag `v1.3` into `$ANIME_STUDIO`"),
]
SELF_CHECK_DIFFERENT = [
    (b"Use --fps 24.", b"Use --fps 30."),
    (b"- LaMa weight: releases/download/v0.1.0/big-lama.pt", b"- LaMa weight: releases/download/v0.2.0/big-lama.pt"),
    (b"Run `add_flashes.py` with --peaks 8.", b"Run `add_flashes.py` with --peaks 9."),
]


def self_check() -> int:
    fails = 0
    for a, b in SELF_CHECK_SAME:
        ok = normalize_pins(a) == normalize_pins(b) and b"vX.Y" in normalize_pins(a)
        print(("PASS" if ok else "FAIL") + "  pin versions ignored: " + a.decode()[:90])
        fails += not ok
    for a, b in SELF_CHECK_DIFFERENT:
        ok = normalize_pins(a) != normalize_pins(b)
        print(("PASS" if ok else "FAIL") + "  other differences still seen: " + a.decode()[:90])
        fails += not ok
    print("SELF-CHECK PASS" if not fails else f"SELF-CHECK FAIL ({fails})")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkout", default=os.environ.get("ANIME_STUDIO", "/workspace/anime-studio"),
                    help="installed anime-studio-tools checkout (default: $ANIME_STUDIO or /workspace/anime-studio)")
    ap.add_argument("--bundle", help=f'path to the "{BUNDLE_DIR_NAME}" folder of a grokbots clone')
    ap.add_argument("--fetch-bundle", action="store_true", help="sparse-clone the bundle from --bundle-git main into a temp dir")
    ap.add_argument("--bundle-git", default=DEFAULT_BUNDLE_GIT, help="git URL for --fetch-bundle (default: %(default)s)")
    ap.add_argument("--repo-url", default=DEFAULT_REPO_URL, help="tools repo for the release-tag check (default: %(default)s)")
    ap.add_argument("--workflows", default="/home/box/agent-data/workflows", help="local skills folder (default: %(default)s)")
    ap.add_argument("--map", help="JSON file {local_skill: bundle_skill} replacing the built-in map of 12 pointer skills")
    ap.add_argument("--no-remote", action="store_true", help="skip the latest-release check (no network)")
    ap.add_argument("--no-local", action="store_true", help="skip check (b), the local pointer skills")
    ap.add_argument("--no-checkout", action="store_true", help="skip check (a), the checkout")
    ap.add_argument("--json", help="also write all items as JSON to this file")
    ap.add_argument("--self-check", action="store_true", help="test that install-pin versions are ignored and other differences are not, then exit")
    ap.add_argument("--quiet", action="store_true", help="print only DRIFT lines and the summary")
    a = ap.parse_args()

    if a.self_check:
        return self_check()
    co = Path(a.checkout).expanduser().resolve()
    mapping = DEFAULT_MAP
    if a.map:
        try:
            mapping = json.loads(Path(a.map).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"cannot read --map: {e}", file=sys.stderr)
            return 2
    rep = Report(a.quiet)
    tmp = None
    bundle = None
    try:
        if a.bundle:
            bundle = Path(a.bundle).expanduser().resolve()
            if not (bundle / "skills").is_dir():
                print(f"--bundle {bundle} has no skills/ folder", file=sys.stderr)
                return 2
        elif a.fetch_bundle:
            tmp = Path(tempfile.mkdtemp(prefix="skill-drift-"))
            try:
                bundle = fetch_bundle(a.bundle_git, tmp)
                rep.info("bundle", f"fetched {a.bundle_git} main")
            except Exception as e:  # network or auth
                rep.skip("bundle", f"could not fetch the bundle: {e}")
        if not a.no_checkout:
            check_checkout(rep, co, bundle, not a.no_remote, a.repo_url)
        if not a.no_local:
            check_local(rep, Path(a.workflows), co, mapping)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    n = rep.n_drift
    print(f"SUMMARY: {n} drift item(s)" if n else "SUMMARY: no drift")
    if a.json:
        Path(a.json).write_text(json.dumps({"drift": n, "items": rep.items}, indent=2) + "\n", encoding="utf-8")
    return 1 if n else 0


if __name__ == "__main__":
    sys.exit(main())
