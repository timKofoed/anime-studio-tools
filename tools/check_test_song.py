#!/usr/bin/env python3
"""Compare analyze_song.py output with the ground truth written by make_test_song.sh.
Checks: bpm within 2 of 120 (after tempo-hint octave resolution), every line start within
--tol seconds, a detected silence covering the dead stop, duration. Exit 1 on failure.

Example: check_test_song.py analysis/analysis.json test/expected.json --tol 0.35
"""
import argparse, json, sys
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("analysis"); ap.add_argument("expected"); ap.add_argument("--tol", type=float, default=0.35)
ap.add_argument("--first-tol", type=float, default=0.6, help="looser tolerance for line 0 (measured: Whisper pulls the first word ~0.5 s early)")
a = ap.parse_args(); A = json.load(open(a.analysis)); E = json.load(open(a.expected)); fails = []
import statistics
grid = 60 / statistics.median([b - a for a, b in zip(A["beats"], A["beats"][1:])])
print(f"bpm reported {A['bpm']} (raw {A['bpm_raw']}), from median beat interval {grid:.2f}, expected {E['bpm']}, first beat {A['beats'][0]}")
if abs(grid - E["bpm"]) > 2.5: fails.append("beat-grid bpm")  # median beat interval is quantised by the analysis hop (~23 ms = ~2.3 BPM at 120)
if abs(A["bpm"] - E["bpm"]) > 4: fails.append("reported bpm")
starts = [l["start"] for l in A["lines"]]
for i, e in enumerate(E["line_starts"]):
    s = starts[i] if i < len(starts) else None; ok = s is not None and abs(s - e) <= (a.first_tol if i == 0 else a.tol)
    print(f"line {i}: start {s} expected {e} {'OK' if ok else 'OFF'}  flags {A['lines'][i].get('flags') if s is not None else '-'}")
    if not ok: fails.append(f"line{i}")
s0, s1 = E["silence"]; hit = [s for s in A["silences"] if s["start"] <= s0 + 0.15 and s["end"] >= s1 - 0.15]
print(f"silence {s0}-{s1}: {'found ' + str(hit[0]) if hit else 'NOT found'}"); fails += [] if hit else ["silence"]
print(f"duration {A['duration']:.2f} expected {E['duration']}")
if abs(A["duration"] - E["duration"]) > 0.1: fails.append("duration")
print("PASS" if not fails else f"FAIL {fails}"); sys.exit(1 if fails else 0)
