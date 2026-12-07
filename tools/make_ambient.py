#!/usr/bin/env python3
"""Write a short procedural ambience bed (no sample library).

    python make_ambient.py --kind fire --duration 44 --output fire_bed.wav --seed 7

Kinds:
  fire   low rumble plus sparse crackles
  night  quieter rumble and a thin high hiss, no crackles
"""
from __future__ import annotations

import argparse
import math
import sys
import wave
from pathlib import Path

import numpy as np


KINDS = ("fire", "night")


def render_fire(n: int, sr: int, rng: np.random.Generator, duration: float) -> np.ndarray:
    white = rng.standard_normal(n)
    rumble = np.cumsum(white)
    kernel = max(1, int(sr * 0.1))
    rumble -= np.convolve(rumble, np.ones(kernel) / kernel, mode="same")
    peak = np.max(np.abs(rumble)) or 1.0
    rumble /= peak
    t = np.arange(n) / sr
    env = 1.0 + 0.3 * np.sin(2 * math.pi * 0.23 * t) + 0.2 * np.sin(2 * math.pi * 0.71 * t)
    bed = 0.12 * rumble * env

    crackle = np.zeros(n)
    for _ in range(int(duration * 9)):
        start = int(rng.integers(0, max(1, n - 2000)))
        length = int(rng.integers(60, 900))
        length = min(length, n - start)
        amp = float(rng.uniform(0.05, 0.5)) ** 1.5
        burst = rng.standard_normal(length) * np.exp(-np.arange(length) / (length / 5.0)) * amp
        crackle[start : start + length] += burst
    crackle = np.diff(crackle, prepend=0.0) * 0.6
    return bed + crackle


def render_night(n: int, sr: int, rng: np.random.Generator, duration: float) -> np.ndarray:
    del duration
    white = rng.standard_normal(n)
    rumble = np.cumsum(white)
    kernel = max(1, int(sr * 0.2))
    rumble -= np.convolve(rumble, np.ones(kernel) / kernel, mode="same")
    peak = np.max(np.abs(rumble)) or 1.0
    rumble /= peak
    hiss = np.diff(white, prepend=0.0)
    hiss_peak = np.max(np.abs(hiss)) or 1.0
    t = np.arange(n) / sr
    env = 1.0 + 0.15 * np.sin(2 * math.pi * 0.11 * t)
    return 0.10 * rumble * env + 0.02 * (hiss / hiss_peak)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--kind", choices=KINDS, default="fire")
    parser.add_argument("--duration", type=float, required=True, help="length in seconds")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--rate", type=int, default=48000)
    args = parser.parse_args()
    if args.duration <= 0:
        print("duration must be positive", file=sys.stderr)
        return 2
    if args.rate <= 0:
        print("rate must be positive", file=sys.stderr)
        return 2

    n = int(round(args.duration * args.rate))
    rng = np.random.default_rng(args.seed)
    if args.kind == "fire":
        audio = render_fire(n, args.rate, rng, args.duration)
    else:
        audio = render_night(n, args.rate, rng, args.duration)

    peak = np.max(np.abs(audio)) or 1.0
    audio = (audio / peak) * 0.35
    pcm = np.clip(audio * 32767.0, -32767, 32767).astype(np.int16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(args.output), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(args.rate)
        f.writeframes(pcm.tobytes())
    print(f"ambient {args.output}  ({args.kind}, {args.duration:.2f}s, {args.rate} Hz)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
