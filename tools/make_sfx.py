#!/usr/bin/env python3
"""Cue-sheet driven sound effects: generate each cue with a swappable provider, then mix a frame-synced SFX stem.

    make_sfx.py gen   --cues sfx/cues.json                  # make missing sounds (cached in sfx/takes/)
    make_sfx.py stem  --cues sfx/cues.json --out work/sfx_stem.wav
    make_sfx.py sheet --cues sfx/cues.json --out sfx/cue_sheet.md

Cue file (times in seconds on the timeline the stem starts at "start"; paths relative to the cue file):
{ "start": 0, "duration": 21.0, "provider": "elevenlabs",
  "cues": [ {"id": "book_land", "t": 18.05, "layer": "hard", "event": "book hits the ground",
             "prompt": "heavy leather-bound book dropping onto forest soil, dull thud, one-shot",
             "dur": 0.8, "sync": "peak", "gain_db": 0, "pan": 0.2, "fade_out": 0.08} ] }
sync: "onset" puts the first audible sample on t (default), "peak" puts the loudest moment on t,
a number puts that many seconds into the trimmed sound on t. layer sets the base level (see LEVELS).
A cue with "file" uses that WAV/MP3 (e.g. a CC0 library sound) instead of generating.

Providers (--provider or per cue "provider"):
  elevenlabs  default; ElevenLabs sound effects API, key from env ELEVENLABS_API_KEY (tools/el_api.py)
  moss        local open model OpenMOSS-Team/MOSS-SoundEffect-v2.0 (Apache-2.0); needs its own install, see docs
  command     any local generator: --cmd 'gen --prompt {prompt} --seconds {seconds} --out {out}'
  file        library sounds only; every cue needs "file"
"""
import argparse, json, os, shlex, subprocess, sys, time
from pathlib import Path
import numpy as np

SR = 48000
# Base level of each layer as RMS dBFS over the sound's audible part, before the cue's gain_db.
# Tuned on a 21 s test: dialogue (prep_line -18 LUFS, +4 dB in assemble_scene) peaks about -12 dB RMS over 400 ms;
# hard hits land about 5-8 dB under it, foley 10-12 dB, beds 15-20 dB. Adjust per cue with gain_db.
LEVELS = {"hard": -16.0, "foley": -22.0, "design": -21.0, "bg": -30.0}
PEAK_CAP = -1.0  # dBFS per cue after levelling

def decode(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()

def write_wav(path, x):
    path.parent.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                        "-c:a", "pcm_s16le", str(path)], input=np.clip(x, -1, 1).astype(np.float32).tobytes())
    if p.returncode: sys.exit(f"ffmpeg failed writing {path}")

def db(v): return 20 * np.log10(max(float(v), 1e-9))

def env_db(x, hop=0.01):
    m = np.abs(x).max(1); n = int(SR * hop)
    fr = m[: len(m) // n * n].reshape(-1, n) if len(m) >= n else m.reshape(1, -1)
    return np.array([db(np.sqrt((f ** 2).mean())) for f in fr]), hop

# ---------------------------------------------------------------- providers
def gen_elevenlabs(prompt, seconds, out, cue):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from el_api import call, check
    body = {"text": prompt, "model_id": cue.get("model", "eleven_text_to_sound_v2"),
            "prompt_influence": cue.get("influence", 0.5), "duration_seconds": round(max(0.5, min(30.0, seconds)), 2)}
    if cue.get("loop"): body["loop"] = True
    r = check(call("POST", "/v1/sound-generation", json=body))
    out.with_suffix(".mp3").write_bytes(r.content)
    return out.with_suffix(".mp3"), r.headers.get("character-cost")

def gen_moss(prompt, seconds, out, cue):
    # Untested on the reference box (no GPU). CUDA per the model card; on Apple Silicon try device="mps"
    # with TORCHDYNAMO_DISABLE=1. Install: see docs/recipes/sfx-foley.md.
    try:
        import torch
        from moss_soundeffect_v2 import MossSoundEffectPipeline
    except ImportError as e:
        sys.exit(f"moss provider not installed ({e}); see docs/recipes/sfx-foley.md, Providers")
    global _moss
    if "_moss" not in globals():
        dev = os.environ.get("MOSS_DEVICE") or ("cuda" if torch.cuda.is_available() else
                                               "mps" if torch.backends.mps.is_available() else "cpu")
        _moss = MossSoundEffectPipeline.from_pretrained("OpenMOSS-Team/MOSS-SoundEffect-v2.0",
                                                        torch_dtype=torch.bfloat16, device=dev)
    audio = _moss(prompt=prompt, seconds=max(1.0, seconds), num_inference_steps=100, cfg_scale=4.0)
    p = out.with_suffix(".wav"); _moss.save_audio(audio, str(p)); return p, "local"

def gen_command(prompt, seconds, out, cue, cmd=None):
    if not cmd: sys.exit("--provider command needs --cmd '... {prompt} ... {seconds} ... {out}'")
    p = out.with_suffix(".wav")
    c = cmd.format(prompt=shlex.quote(prompt), seconds=f"{seconds:.2f}", out=shlex.quote(str(p)))
    subprocess.run(c, shell=True, check=True); return p, "local"

PROVIDERS = {"elevenlabs": gen_elevenlabs, "moss": gen_moss, "command": gen_command}

# ---------------------------------------------------------------- processing
def qa(x):
    """Problems with a raw take. Sparse sounds (drips, ticks) are mostly silence by design, so only
    flag a take that is nearly empty, very quiet (often noise only), or clipped."""
    e, _ = env_db(x); pk = np.abs(x).max()
    probs = []
    if pk < 10 ** (-45 / 20) or (e > e.max() - 30).mean() < 0.02: probs.append("near-silent")
    elif pk < 10 ** (-30 / 20): probs.append("quiet")
    if (np.abs(x) > 0.999).sum() > 10: probs.append("clipped")
    return probs

def prepare(x, cue):
    """Trim the lead-in, cut to length, fade, level to the layer target. Returns (audio, sync_offset_s)."""
    m = np.abs(x).max(1); pk = m.max() or 1.0
    on = int(np.argmax(m > pk * 10 ** (-40 / 20)))
    x = x[max(0, on - int(0.005 * SR)):]
    n = int(float(cue.get("dur", len(x) / SR)) * SR)
    x = x[:n] if len(x) >= n else np.pad(x, ((0, n - len(x)), (0, 0)))
    fo = int(float(cue.get("fade_out", 0.04)) * SR); fi = int(float(cue.get("fade_in", 0.002)) * SR)
    if fo: x[-fo:] *= np.linspace(1, 0, fo)[:, None]
    if fi: x[:fi] *= np.linspace(0, 1, fi)[:, None]
    e, hop = env_db(x)
    act = e > e.max() - 30
    rms = db(np.sqrt(np.mean([10 ** (v / 10) for v in e[act]]))) if act.any() else -90
    x = x * 10 ** ((LEVELS.get(cue.get("layer", "hard"), -24) + float(cue.get("gain_db", 0)) - rms) / 20)
    cap = 10 ** (PEAK_CAP / 20); pk = np.abs(x).max()
    if pk > cap: x *= cap / pk  # spiky one-shots: keep the transient below the cap instead of crushing the stem
    sync = cue.get("sync", "onset")
    if sync == "onset": off = 0.005
    elif sync == "peak": off = float(np.argmax(np.abs(x).max(1))) / SR
    else: off = float(sync)
    pan = float(cue.get("pan", 0))
    if pan:
        a = (pan + 1) * np.pi / 4; x = x * np.array([np.cos(a), np.sin(a)]) * np.sqrt(2)
    return x, off

def take_path(root, cue):
    return root / "takes" / f"{cue['id']}_{cue.get('take', 1)}"

def find_take(root, cue):
    if cue.get("file"):
        p = Path(cue["file"]); return p if p.is_absolute() else root / p
    for ext in (".wav", ".mp3"):
        p = take_path(root, cue).with_suffix(ext)
        if p.is_file(): return p
    return None

def cmd_gen(cfg, root, a):
    logp = root / "takes" / "gen_log.jsonl"; total = 0
    for cue in cfg["cues"]:
        if a.only and cue["id"] not in a.only: continue
        prov = cue.get("provider") or a.provider or cfg.get("provider", "elevenlabs")
        if cue.get("file") or prov == "file":
            if not find_take(root, cue): sys.exit(f"{cue['id']}: file provider but no file")
            continue
        if find_take(root, cue) and not a.force: continue
        out = take_path(root, cue); out.parent.mkdir(parents=True, exist_ok=True)
        secs = max(0.5, 1.3 * float(cue.get("dur", 1.0)))  # short takes come back with lead-in; ask a bit longer
        for attempt in range(1 + a.retries):
            f = PROVIDERS[prov] if prov != "command" else (lambda *z: gen_command(*z, cmd=a.cmd))
            p, cost = f(cue["prompt"], secs, out, cue)
            probs = qa(decode(p))
            rec = {"id": cue["id"], "provider": prov, "prompt": cue["prompt"], "seconds": round(secs, 2),
                   "cost": cost, "qa": probs, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            with open(logp, "a") as fh: fh.write(json.dumps(rec) + "\n")
            try: total += int(cost)
            except (TypeError, ValueError): pass
            print(f"{cue['id']:<16} {prov:<10} {secs:5.2f}s cost={cost} {'QA: ' + ','.join(probs) if probs else 'ok'}")
            if not probs: break
    print(f"credits this run (from provider headers): {total}")

def cmd_stem(cfg, root, a):
    T = float(cfg["duration"]); t0 = float(cfg.get("start", 0))
    stem = np.zeros((int(T * SR) + 1, 2), np.float32); rows = []
    for cue in cfg["cues"]:
        p = find_take(root, cue)
        if not p: sys.exit(f"{cue['id']}: no take yet (run gen)")
        x, off = prepare(decode(p), cue)
        s = int(round((float(cue["t"]) - t0 - off) * SR))
        a0, b0 = max(0, s), min(len(stem), s + len(x))
        if b0 > a0: stem[a0:b0] += x[a0 - s:b0 - s]
        rows.append((cue["id"], float(cue["t"]), db(np.abs(x).max())))
        print(f"{cue['id']:<16} t={float(cue['t']):7.2f} peak={rows[-1][2]:6.1f} dBFS sync_in_take={off:.3f}s")
    pk = np.abs(stem).max()
    if pk > 0.9: stem *= 0.89 / pk; print(f"stem peak {db(pk):.1f} dBFS, scaled to -1 dBFS")
    write_wav(a.out, stem)
    print(f"wrote {a.out} ({T:.3f} s, {len(rows)} cues)")

def cmd_sheet(cfg, root, a):
    t0 = float(cfg.get("start", 0)); prov = cfg.get("provider", "elevenlabs")
    lines = ["| time | event | sound | layer | source |", "|---|---|---|---|---|"]
    for c in sorted(cfg["cues"], key=lambda c: float(c["t"])):
        src = f"file {c['file']}" if c.get("file") else (c.get("provider") or prov)
        tt = float(c["t"]); lab = f"{tt:.2f}" + (f" ({tt - t0:.2f})" if t0 else "")
        lines.append(f"| {lab} | {c.get('event', '')} | {c.get('prompt', '')} | {c.get('layer', 'hard')} | {src} |")
    a.out.write_text("\n".join(lines) + "\n"); print(f"wrote {a.out}")

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["gen", "stem", "sheet"]); ap.add_argument("--cues", type=Path, required=True)
    ap.add_argument("--out", type=Path); ap.add_argument("--provider", choices=list(PROVIDERS) + ["file"])
    ap.add_argument("--cmd", help="command template for --provider command")
    ap.add_argument("--only", nargs="*"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--retries", type=int, default=1, help="extra takes when QA fails")
    a = ap.parse_args()
    cfg = json.loads(a.cues.read_text()); root = a.cues.resolve().parent
    if a.action in ("stem", "sheet") and not a.out: sys.exit("--out is required")
    {"gen": cmd_gen, "stem": cmd_stem, "sheet": cmd_sheet}[a.action](cfg, root, a)

if __name__ == "__main__":
    main()
