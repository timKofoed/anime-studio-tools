#!/usr/bin/env python3
"""Assemble a scene from a JSON config: frame-exact concat, fades, re-voiced lines, ambience with ducking.

    assemble_scene.py --config scene.json --dry-run          # boundary table only
    assemble_scene.py --config scene.json --output final/scene.mp4 --report work/report.json
    assemble_scene.py --config scene.json --output final/scene.mp4 --sync-check   # then lip-sync check the cut

Config (paths relative to the config file unless absolute):
{ "fps": 24, "size": [1280, 720], "crf": 18, "fade_in": 0.5, "fade_out": 1.0,
  "ambient": {"path": "work/bed.wav", "volume": 1.0, "duck": true, "offset": 0},
  "sfx": {"path": "work/sfx_stem.wav", "gain_db": 0},   (stem from tools/make_sfx.py; optional)
  "fit": "cover",  (per shot too: cover = fill + centre-crop, pad, or stretch)
  "voice_gain_db": 4, "clip_gain_db": 0, "limit": 0.84, "master_gain_db": -1.5,
  "shots": [ {"id": "s1", "src": "shots/s1.mp4", "in": 0, "frames": 120},
             {"id": "s2", "src": "work/s2_warp.mp4", "in": 0, "frames": 70, "speaker": "A", "line": "Text.",
              "voice": {"wav": "lines/line1.wav", "offset": 0.36}} ] }
A shot with "voice" drops its own clip audio (set "clip_audio": true to keep it) and plays the WAV
"offset" seconds after the shot starts (warp_lipsync.py prints that as audio_offset); a negative offset
cuts the start of the line (for an excerpt that starts mid-line). ambient "offset" starts the bed that far in.
The sfx stem (tools/make_sfx.py) is laid from 0 s and is not ducked; keep hits out of words when spotting.
Mark a voice-over (speaker not on screen) with "vo": true so sync_check.py skips it. --sync-check runs sync_check.py on the
finished cut (writes <output>_sync.json/.md) plus <output>_sync.failures.json (failing shots, time ranges, reasons, overall); exit 1 fail, 2 review only.
--qa runs qa_gate.py on the finished cut (sync, black/frozen/duplicate frames, pops, loudness, SFX cues, dialogue stem,
and the "viseme"/"composite" shots; writes <output>_qa.json/.md with a look_at list of the only frames to inspect); exit 1 fail,
2 review only. It includes the sync check, so --qa makes --sync-check redundant. Use it on every section and on the final cut.
With "duck", the ambience is sidechain-compressed under the dialogue. The last frame is fully black.
"cut_fade_ms": 8 gives every shot's clip audio (and every voice WAV) an 8 ms fade in and out, so no join clicks.
"declick": [[283.6, 283.75], ...] runs ffmpeg adeclick only inside those time ranges of the final mix (seconds).
qa_autofix.py sets both from the gate's audio_pops items.
"""
import argparse, json, subprocess, sys
from pathlib import Path

def res(p, root):
    p = Path(p); return p if p.is_absolute() else (root / p).resolve()

def has_audio(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    return bool(r.stdout.strip())

def table(cfg):
    fps = int(cfg.get("fps", 24)); t = 0; rows = []
    for s in cfg["shots"]:
        n = int(s["frames"])
        rows.append({"id": s["id"], "src": s["src"], "in": int(s.get("in", 0)), "frames": n,
                     "start_s": round(t / fps, 3), "end_s": round((t + n) / fps, 3),
                     "speaker": s.get("speaker"), "line": s.get("line"),
                     "voice": (s.get("voice") or {}).get("wav")})
        t += n
    return rows, t

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, required=True); ap.add_argument("--output", type=Path)
    ap.add_argument("--root", type=Path); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--sync-check", action="store_true", help="run sync_check.py on the finished cut")
    ap.add_argument("--qa", action="store_true", help="run qa_gate.py on the finished cut (includes the sync check)")
    ap.add_argument("--qa-skip", default="", help="comma list of qa_gate checks to skip, e.g. transcript for a quick pass")
    a = ap.parse_args()
    cfg = json.loads(a.config.read_text()); root = (a.root or a.config.resolve().parent).resolve()
    fps = int(cfg.get("fps", 24)); W, H = cfg.get("size", [1280, 720])
    rows, total = table(cfg); T = total / fps
    print(f"total {total} frames ({T:.3f} s at {fps} fps)")
    for r in rows:
        lab = f"{r['speaker']}: {r['line']}" if r.get("line") else ""
        print(f"{r['id']:<8}{r['in']:>6}{r['frames']:>7}{r['start_s']:>9.3f}{r['end_s']:>9.3f}  {lab[:60]}")
    if a.report:
        a.report.write_text(json.dumps({"fps": fps, "frames": total, "shots": rows}, indent=2) + "\n")
    if a.dry_run: return 0
    out = a.output or root / "scene.mp4"
    fi, fo = float(cfg.get("fade_in", 0) or 0), float(cfg.get("fade_out", 0) or 0)
    inputs, fc, cl, voices = [], [], [], []
    t = 0
    for k, s in enumerate(cfg["shots"]):
        src = res(s["src"], root)
        if not src.is_file(): sys.exit(f"missing {src}")
        inputs += ["-i", str(src)]
        i0, n = int(s.get("in", 0)), int(s["frames"])
        fit = s.get("fit", cfg.get("fit", "cover"))
        if fit == "stretch":
            sc = f"scale={W}:{H}:flags=lanczos"
        elif fit == "pad":
            sc = f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2"
        else:  # cover: fill the frame and centre-crop, never distort
            sc = f"scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H}"
        fc.append(f"[{k}:v:0]trim=start_frame={i0}:end_frame={i0 + n},setpts=PTS-STARTPTS,"
                  f"{sc},setsar=1,fps={fps},format=yuv420p[v{k}]")
        keep = s.get("clip_audio", "voice" not in s); cf = float(s.get("cut_fade_ms", cfg.get("cut_fade_ms", 0)) or 0) / 1000
        if keep and has_audio(src):
            fades = f",afade=t=in:d={cf:.4f},afade=t=out:st={max(0.0, n / fps - cf):.4f}:d={cf:.4f}" if cf > 0 else ""
            fc.append(f"[{k}:a]atrim=start={i0 / fps}:end={(i0 + n) / fps},asetpts=PTS-STARTPTS,aresample=48000,"
                      f"aformat=sample_fmts=fltp:channel_layouts=stereo,apad=whole_dur={n / fps}{fades}[c{k}]")
        else:
            fc.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{n / fps}[c{k}]")
        cl.append(f"[c{k}]")
        if s.get("voice"):
            voices.append((res(s["voice"]["wav"], root), t / fps + float(s["voice"].get("offset", 0))))
        t += n
    N = len(cfg["shots"])
    fc.append("".join(f"[v{k}]" for k in range(N)) + f"concat=n={N}:v=1:a=0[vc]")
    fc.append("".join(cl) + f"concat=n={N}:v=0:a=1,volume={cfg.get('clip_gain_db', 0)}dB[clip]")
    vf = []
    if fi > 0: vf.append(f"fade=t=in:st=0:d={fi}")
    if fo > 0: vf.append(f"fade=t=out:st={T - fo:.4f}:d={fo - 1 / fps:.4f}")  # ends one frame early: last frame black
    fc.append(f"[vc]{','.join(vf) or 'null'}[vo]")
    idx = N; mix = ["[clip]"]
    if voices:
        lab = []
        for wav, off in voices:
            if not wav.is_file(): sys.exit(f"missing {wav}")
            inputs += ["-i", str(wav)]; ms = max(0, int(round(off * 1000)))
            cut = f"atrim=start={-off:.4f},asetpts=PTS-STARTPTS," if off < 0 else ""
            vcf = float(cfg.get("cut_fade_ms", 0) or 0) / 1000
            if vcf > 0: cut += f"afade=t=in:d={vcf:.4f},areverse,afade=t=in:d={vcf:.4f},areverse,"
            fc.append(f"[{idx}:a]{cut}aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                      f"volume={cfg.get('voice_gain_db', 4)}dB,adelay={ms}|{ms},apad=whole_dur={T}[d{idx}]")
            lab.append(f"[d{idx}]"); idx += 1
        fc.append("".join(lab) + f"amix=inputs={len(lab)}:duration=longest:normalize=0,atrim=0:{T},asplit=2[dlg][key]")
        mix.append("[dlg]")
    amb = cfg.get("ambient") or {}
    if amb.get("path"):
        p = res(amb["path"], root)
        if not p.is_file(): sys.exit(f"missing {p}")
        inputs += ["-stream_loop", "-1", "-i", str(p)]; ao = float(amb.get("offset", 0))
        fc.append(f"[{idx}:a]atrim={ao}:{ao + T},asetpts=PTS-STARTPTS,aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                  f"volume={amb.get('volume', 1.0)}[bed0]"); idx += 1
        if voices and amb.get("duck", True):
            fc.append("[bed0][key]sidechaincompress=threshold=0.02:ratio=4:attack=40:release=500:makeup=1[bed]")
        else:
            if voices: fc.append("[key]anullsink")
            fc.append("[bed0]anull[bed]")
        mix.append("[bed]")
    elif voices:
        fc.append("[key]anullsink")
    sfx = cfg.get("sfx") or {}
    if sfx.get("path"):
        p = res(sfx["path"], root)
        if not p.is_file(): sys.exit(f"missing {p}")
        inputs += ["-i", str(p)]
        fc.append(f"[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                  f"volume={sfx.get('gain_db', 0)}dB,apad=whole_dur={T},atrim=0:{T}[sfx]"); idx += 1
        mix.append("[sfx]")
    af = [f"amix=inputs={len(mix)}:duration=first:normalize=0"]
    dk = [r for r in cfg.get("declick", []) if len(r) == 2]
    if dk: af.append("adeclick=t=2:enable='" + "+".join(f"between(t,{float(a):.3f},{float(b):.3f})" for a, b in dk) + "'")
    if fi > 0: af.append(f"afade=t=in:st=0:d={fi}")
    if fo > 0: af.append(f"afade=t=out:st={T - fo:.4f}:d={fo}")
    af += [f"alimiter=limit={cfg.get('limit', 0.84)}", f"volume={cfg.get('master_gain_db', -1.5)}dB"]
    fc.append("".join(mix) + ",".join(af) + "[ao]")
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(fc), "-map", "[vo]", "-map", "[ao]",
                    "-c:v", "libx264", "-crf", str(cfg.get("crf", 18)), "-preset", "medium", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-frames:v", str(total), "-t", f"{T:.4f}", str(out)], check=True)
    print(f"wrote {out} ({total} frames); voices at " + ", ".join(f"{o:.2f}s" for _, o in voices))
    if a.qa:
        gate = Path(__file__).resolve().parent / "qa_gate.py"
        cmd = [sys.executable, str(gate), "--config", str(a.config), "--video", str(out), "--out", str(out.with_suffix("")) + "_qa"]
        if a.qa_skip: cmd += ["--skip", a.qa_skip]
        rc = subprocess.run(cmd).returncode
        print(f"qa gate: {['PASS', 'FAIL', 'REVIEW'][rc] if rc < 3 else 'ERROR'}; frames to look at: {out.with_suffix('')}_qa.json (look_at)")
        return rc
    if a.sync_check and voices:
        chk = Path(__file__).resolve().parent / "sync_check.py"
        rc = subprocess.run([sys.executable, str(chk), "scene", "--config", str(a.config), "--video", str(out),
                             "--out", str(out.with_suffix("")) + "_sync"]).returncode
        print(f"sync check: {['PASS', 'FAIL', 'REVIEW'][rc] if rc < 3 else 'ERROR'}; failing shots + time ranges: {out.with_suffix('')}_sync.failures.json")
        return rc
    return 0

if __name__ == "__main__":
    sys.exit(main())
