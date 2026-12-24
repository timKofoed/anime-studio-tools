#!/usr/bin/env python3
"""Audio sync check: cross-correlate the render's audio against the reference song section
(song starting at --song-start seconds) in several windows and report the lag in samples
and ms. A frame-exact mux gives lag 0 and correlation close to 1 (fades lower it).

Example: audio_sync.py final.mp4 song.m4a --song-start 28.583333 --windows 1,10,20
"""
import argparse, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vq import audio_mono


def best_lag(x, m, zero_idx, max_lag):
    """Vectorized normalized cross-correlation via FFT. Returns (best_corr, best_lag_samples)."""
    x = np.asarray(x, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    n = len(x)
    if n == 0 or len(m) < n:
        return 0.0, 0
    k_lo = max(0, zero_idx - max_lag)
    k_hi = min(len(m) - n, zero_idx + max_lag)
    if k_hi < k_lo:
        return 0.0, 0
    sub = m[k_lo : k_hi + n]
    n_fft = 1 << (len(sub) + n - 1).bit_length()
    cc = np.fft.irfft(
        np.fft.rfft(sub, n_fft) * np.conj(np.fft.rfft(x, n_fft)), n_fft
    )[: k_hi - k_lo + 1]
    cs = np.concatenate(([0.0], np.cumsum(sub * sub)))
    y_norm = np.sqrt(np.maximum(0.0, cs[n:] - cs[:-n]))
    x_norm = float(np.linalg.norm(x))
    corrs = cc / (x_norm * y_norm + 1e-12)
    idx = int(np.argmax(corrs))
    return float(corrs[idx]), int((k_lo + idx) - zero_idx)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video"); ap.add_argument("song"); ap.add_argument("--song-start", type=float, default=0.0)
    ap.add_argument("--windows", default="1,5,10", help="window starts in seconds of the render")
    ap.add_argument("--len", type=float, default=2.0); ap.add_argument("--max-lag-ms", type=float, default=200)
    ap.add_argument("--sr", type=int, default=16000); ap.add_argument("--tol-ms", type=float, default=1.0)
    a = ap.parse_args()
    bad = False; max_lag_s = a.max_lag_ms / 1000.0; L = int(round(max_lag_s * a.sr))
    for w in [float(x) for x in a.windows.split(",")]:
        w_start = max(0.0, w)
        x = audio_mono(a.video, a.sr, w_start, a.len)
        song_target = a.song_start + w_start
        m_start = max(0.0, song_target - max_lag_s)
        m_len = max(0.0, (song_target + a.len + max_lag_s) - m_start)
        m = audio_mono(a.song, a.sr, m_start, m_len)
        zero_idx = int(round((song_target - m_start) * a.sr))
        best, bl = best_lag(x, m, zero_idx, L)
        ms = bl / a.sr * 1000.0; ok = abs(ms) <= a.tol_ms; bad |= not ok
        print(f"window {w_start:.2f}s: lag {bl} samples ({ms:+.2f} ms) corr {best:.4f} {'OK' if ok else 'OFF'}")
    print("PASS" if not bad else "FAIL"); sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
