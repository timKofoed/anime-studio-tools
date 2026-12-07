"""Audio helpers for the re-voice tools: ffmpeg decode to float32 mono, speech activity, whisper words."""
import subprocess
import numpy as np

def load(path, sr=16000):
    """Decode any audio/video file with ffmpeg (faster-whisper's own file decoding can fail on PyAV metadata)."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()

def frame_db(x, sr=16000, hop=0.02):
    n = int(sr * hop); fr = x[: len(x) // n * n].reshape(-1, n)
    return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9), hop

def speech_span(x, sr=16000, thr_db=-45.0):
    db, hop = frame_db(x, sr)
    act = np.where(db > thr_db)[0]
    if not len(act):
        return None, None, 0.0
    gaps = np.diff(act)
    return act[0] * hop, (act[-1] + 1) * hop, float((gaps.max() - 1) * hop) if len(gaps) else 0.0

def energy_phrases(x, sr=16000, thr_db=-40.0, min_gap=0.25, min_len=0.12):
    """Phrase spans from loudness alone (fallback when whisper misses words)."""
    db, hop = frame_db(x, sr)
    on = db > thr_db; spans = []; s = None
    for i, v in enumerate(on):
        if v and s is None: s = i
        if not v and s is not None: spans.append([s * hop, i * hop]); s = None
    if s is not None: spans.append([s * hop, len(on) * hop])
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] < min_gap: merged[-1][1] = b
        else: merged.append([a, b])
    return [[round(a, 2), round(b, 2)] for a, b in merged if b - a >= min_len]

_model = {}
def whisper_words(x, model="small", language="en"):
    from faster_whisper import WhisperModel
    if model not in _model:
        _model[model] = WhisperModel(model, device="cpu", compute_type="int8")
    segs, _ = _model[model].transcribe(x, beam_size=5, word_timestamps=True, vad_filter=False, language=language)
    return [{"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2)} for s in segs for w in s.words]

def group_phrases(words, gap=0.25):
    out = []
    for w in words:
        if out and w["s"] - out[-1]["e"] < gap:
            out[-1]["e"] = w["e"]; out[-1]["text"] += " " + w["w"]
        else:
            out.append({"s": w["s"], "e": w["e"], "text": w["w"]})
    return out
