#!/usr/bin/env python3
"""Speech-to-text check of spoken lines in an assembled scene.

    python transcribe_check.py final/scene.mp4 --config scene.json

Uses faster-whisper. Audio is decoded with ffmpeg (16 kHz mono) so the
check does not depend on a particular PyAV build. Prints every expected
line from the config against what was heard in that time window, then a
full transcript.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_audio(path: Path, rate: int = 16000):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(rate),
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    import numpy as np

    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def normalise(text: str) -> str:
    text = text.lower()
    text = text.replace("…", "...").replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def coverage(expected: str, heard: str) -> float:
    exp_words = [w for w in normalise(expected).split() if w]
    heard_set = set(normalise(heard).split())
    if not exp_words:
        return 1.0
    return sum(1 for w in exp_words if w in heard_set) / len(exp_words)


def shot_windows(config: dict[str, Any]) -> list[dict[str, Any]]:
    fps = int(config.get("fps", 24))
    t = 0
    rows: list[dict[str, Any]] = []
    for shot in config.get("shots", []):
        frames = int(shot["frames"])
        start, end = t / fps, (t + frames) / fps
        t += frames
        if shot.get("line"):
            rows.append(
                {
                    "id": shot["id"],
                    "start_s": start,
                    "end_s": end,
                    "speaker": shot.get("speaker"),
                    "line": shot["line"],
                }
            )
    return rows


def transcribe(audio, model_name: str, language: str):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise SystemExit(
            "faster-whisper is not installed. "
            "pip install -r skills/page-to-anime-scene/scripts/requirements.txt"
        ) from exc

    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(audio, language=language, word_timestamps=True)
    return [
        {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip(),
         "words": [{"start": float(w.start), "end": float(w.end), "text": w.word.strip()}
                   for w in (seg.words or [])]}
        for seg in segments
    ]


def heard_in_window(segments: list[dict[str, Any]], start: float, end: float) -> str:
    # Whisper segments can span several shots, so assign single words by their midpoint
    # when word timestamps exist (avoids false MISS/PARTIAL for lines near a cut).
    if any(seg.get("words") for seg in segments):
        words = [w["text"] for seg in segments for w in seg.get("words", [])
                 if start - 0.3 <= (w["start"] + w["end"]) / 2 <= end + 0.3]
        return " ".join(words).strip()
    parts: list[str] = []
    for seg in segments:
        if seg["end"] < start - 0.25 or seg["start"] > end + 0.25:
            continue
        parts.append(seg["text"])
    return " ".join(parts).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, help="scene JSON with expected lines")
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="en")
    parser.add_argument("--threshold", type=float, default=0.7, help="word coverage for a HIT")
    args = parser.parse_args()
    if not args.video.is_file():
        print(f"missing video: {args.video}", file=sys.stderr)
        return 2

    audio = load_audio(args.video)
    segments = transcribe(audio, args.model, args.language)

    print("transcript:")
    if not segments:
        print("  (none)")
    for seg in segments:
        print(f"  {seg['start']:6.2f}-{seg['end']:6.2f}  {seg['text']}")

    if not args.config:
        return 0

    config = json.loads(args.config.read_text())
    expected = shot_windows(config)
    if not expected:
        print("no expected lines in the config")
        return 0

    print("\nexpected lines:")
    misses = 0
    for row in expected:
        heard = heard_in_window(segments, row["start_s"], row["end_s"])
        score = coverage(row["line"], heard)
        if score >= args.threshold:
            status = "HIT"
        elif score > 0:
            status = "PARTIAL"
            misses += 1
        else:
            status = "MISS"
            misses += 1
        speaker = row.get("speaker")
        label = f"{row['id']} {speaker}: " if speaker else f"{row['id']}: "
        print(
            f"  {status:7} {row['start_s']:6.2f}-{row['end_s']:6.2f}  "
            f"{label}{row['line']}"
        )
        print(f"          heard: {heard or '(silence)'}")
        print(f"          coverage: {score:.2f}")

    if misses:
        print(f"\n{misses} expected line(s) missed or partial")
        return 1
    print("\nall expected lines heard")
    return 0


if __name__ == "__main__":
    sys.exit(main())
