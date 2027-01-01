#!/usr/bin/env python3
"""beats_to_cues.py - turn analyze_song.py output into a cues.json for code-rendered shots.

cues.json is the single source of truth for timed light events (lightning, flashes,
magic pulses): the scene page reads it as window.CUES, cue_relight_composite.py
relights the character from it, and check_code_render.py verifies the rendered
frames against it. Times are clip-relative seconds; frames are exact integers.

Examples
  # every 2nd beat of the song slice 70..79 s, snapped to 30 fps frames
  beats_to_cues.py analysis.json -o cues.json --start 70 --duration 9 --fps 30 --every 2

  # only bar downbeats
  beats_to_cues.py analysis.json -o cues.json --start 70 --duration 9 --source bars

  # hand-picked song times (absolute song seconds), with per-event overrides
  beats_to_cues.py analysis.json -o cues.json --start 70 --duration 9 --at 71.517,73.352,75.209,77.996 \
      --set 2:x=0.3,double=1 --set 3:x=0.72,double=1,intensity=1.0
"""
from __future__ import annotations

import argparse
import json
import sys

DEFAULT_ENVELOPE = {
    "pre_level": 0.22,        # one frame before the peak (leader stroke)
    "hold_level": 0.86,       # one frame after the peak
    "decay": 0.32,            # exp decay per frame after that
    "restrike_level": 0.82,
    "restrike_decay": 0.36,
    "restrike_frames": 10,
}


def pick_times(analysis: dict, source: str) -> list[float]:
    if source == "beats":
        vals = analysis.get("beats") or []
    elif source == "bars":
        vals = analysis.get("bars") or []
    elif source == "onsets":
        vals = analysis.get("onset_peaks") or []
    else:
        raise SystemExit(f"unknown --source {source}")
    out = []
    for v in vals:
        if isinstance(v, dict):
            v = v.get("t", v.get("time"))
        if v is not None:
            out.append(float(v))
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("analysis", help="analysis.json written by analyze_song.py")
    ap.add_argument("-o", "--output", required=True, help="cues.json to write")
    ap.add_argument("--start", type=float, default=0.0, help="song time (s) that becomes clip frame 0")
    ap.add_argument("--duration", type=float, required=True, help="clip length in seconds")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--source", choices=["beats", "bars", "onsets"], default="beats")
    ap.add_argument("--every", type=int, default=1, help="keep every Nth candidate (default 1)")
    ap.add_argument("--offset", type=int, default=0, help="skip this many candidates before --every")
    ap.add_argument("--at", help="comma list of absolute song times (s) to use instead of --source")
    ap.add_argument("--min-gap", type=float, default=0.0, help="drop events closer than this many seconds to the previous kept one")
    ap.add_argument("--margin", type=int, default=1, help="skip events within this many frames of the clip start/end")
    ap.add_argument("--kind", default="lightning", help="event kind label (lightning, flash, magic...)")
    ap.add_argument("--intensity", type=float, default=0.85)
    ap.add_argument("--duration-frames", type=int, default=14, help="frames an event stays active after its peak")
    ap.add_argument("--x-cycle", default="0.25,0.8,0.35,0.7", help="comma list of x positions (0..1) cycled over events")
    ap.add_argument("--y", type=float, default=0.74, help="event origin y (0..1, top-down)")
    ap.add_argument("--seed", type=int, default=100, help="base seed; event i gets seed+i*106+1")
    ap.add_argument("--set", action="append", default=[], metavar="IDX:KEY=VAL[,KEY=VAL]",
                    help="override fields of event IDX (0-based), e.g. 2:x=0.3,double=1,intensity=1")
    args = ap.parse_args()

    analysis = json.load(open(args.analysis))
    if args.at:
        times = sorted(float(s) for s in args.at.split(",") if s.strip())
    else:
        times = pick_times(analysis, args.source)
        times = times[args.offset:: max(1, args.every)]

    n_frames = int(round(args.duration * args.fps))
    end = args.start + args.duration
    xs = [float(v) for v in args.x_cycle.split(",") if v.strip()]
    events = []
    last_t = None
    for t in times:
        if t < args.start or t >= end:
            continue
        rel = t - args.start
        frame = int(round(rel * args.fps))
        if frame < args.margin or frame > n_frames - 1 - args.margin:
            continue
        if events and events[-1]["peak_frame"] == frame:
            continue
        if last_t is not None and args.min_gap > 0 and (t - last_t) < args.min_gap:
            continue
        i = len(events)
        events.append({
            "name": f"{args.kind}_{i + 1}",
            "kind": args.kind,
            "song_time_s": round(t, 4),
            "clip_time_s": round(rel, 4),
            "peak_frame": frame,
            "peak_s": round(frame / args.fps, 4),
            "snap_error_ms": round((frame / args.fps - rel) * 1000, 1),
            "intensity": args.intensity,
            "x": xs[i % len(xs)] if xs else 0.5,
            "y": args.y,
            "seed": args.seed + i * 106 + 1,
            "duration_frames": args.duration_frames,
        })
        last_t = t

    for spec in args.set:
        try:
            idx_s, rest = spec.split(":", 1)
            idx = int(idx_s)
            ev = events[idx]
            for kv in rest.split(","):
                k, v = kv.split("=", 1)
                k = k.strip()
                if k == "double":
                    if float(v):
                        ev.setdefault("restrike_offset_frames", 4)
                    else:
                        ev.pop("restrike_offset_frames", None)
                    continue
                try:
                    val = float(v)
                    if k.endswith("_frames") or k == "seed":
                        val = int(val)
                except ValueError:
                    val = v
                ev[k] = val
        except (ValueError, IndexError) as e:
            raise SystemExit(f"bad --set {spec!r}: {e}")

    cues = {
        "fps": args.fps,
        "num_frames": n_frames,
        "duration_s": round(n_frames / args.fps, 4),
        "width": args.width,
        "height": args.height,
        "song_analysis": args.analysis,
        "song_offset_s": args.start,
        "envelope": DEFAULT_ENVELOPE,
        "events": events,
    }
    json.dump(cues, open(args.output, "w"), indent=2)
    print(f"wrote {args.output}: {len(events)} events over {n_frames} frames @ {args.fps} fps")
    for i, e in enumerate(events):
        extra = f" restrike +{e['restrike_offset_frames']}" if e.get("restrike_offset_frames") else ""
        print(f"  [{i}] {e['name']}: song {e['song_time_s']:.3f}s -> frame {e['peak_frame']} "
              f"({e['peak_s']:.3f}s, snap {e['snap_error_ms']:+.1f} ms) x={e['x']}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
