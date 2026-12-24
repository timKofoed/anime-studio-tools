"""Shared helpers for the Music Video Creator scripts (frame IO via OpenCV + ffmpeg)."""
import subprocess, json, cv2, numpy as np

def probe(path):
    """Return dict(width, height, fps, frames, duration) using ffprobe (frames counted exactly)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
                          "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    j = json.loads(out); s = j["streams"][0]; n, d = s["r_frame_rate"].split("/")
    return dict(width=int(s["width"]), height=int(s["height"]), fps=float(n) / float(d),
                frames=int(s.get("nb_read_frames", 0)), duration=float(j["format"]["duration"]))

def read_frames(path, size=None, limit=None):
    """Load all frames (BGR uint8) into a list; optionally resize to size=(w,h)."""
    cap = cv2.VideoCapture(path); fr = []
    try:
        while limit is None or len(fr) < limit:
            ok, f = cap.read()
            if not ok: break
            if size and (f.shape[1], f.shape[0]) != tuple(size):
                f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA)
            fr.append(f)
    finally:
        cap.release()
    return fr

def iter_frames(path):
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, f = cap.read()
            if not ok: return
            yield f
    finally:
        cap.release()

class Writer:
    """Pipe BGR frames into ffmpeg -> libx264 yuv420p (default crf 18)."""
    def __init__(self, path, w, h, fps=24, crf=18):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                   "-pix_fmt", "yuv420p", "-crf", str(crf), path],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.n = 0
    def write(self, f):
        self.p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes()); self.n += 1
    def close(self):
        try: self.p.stdin.close()
        except BrokenPipeError: pass
        err = self.p.stderr.read().decode("utf-8", "replace").strip() if self.p.stderr else ""
        rc = self.p.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc}: {err}" if err else f"ffmpeg exited {rc}")
        return self.n

def envelope(t, peaks, up=0.2, hold=1.0, down=0.2):
    """Flash envelope 0..1. Full light starts at each peak time; ramp starts `up` earlier."""
    v = 0.0
    for p in peaks:
        a, b, c, d = p - up, p, p + hold, p + hold + down
        if a <= t < b: v = max(v, (t - a) / up if up > 0 else 1.0)
        elif b <= t <= c: v = 1.0
        elif c < t <= d: v = max(v, (d - t) / down if down > 0 else 0.0)
    return v

def parse_times(s):
    return [float(x) for x in s.split(",") if x.strip()] if s else []

def flow_dx(frames_iter, size=(848, 480), max_pts=400):
    """Global per-frame motion: median Lucas-Kanade displacement of good features.
    Returns arrays dx, dy (length n-1). Robust to rain noise; dark skies are fine."""
    p = None; dx = []; dy = []
    for f in frames_iter:
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(f, size), cv2.COLOR_BGR2GRAY), (3, 3), 0)
        if p is not None:
            pts = cv2.goodFeaturesToTrack(p, max_pts, 0.01, 8)
            if pts is None or len(pts) == 0: dx.append(0.0); dy.append(0.0)
            else:
                n, st, _ = cv2.calcOpticalFlowPyrLK(p, g, pts, None, winSize=(21, 21), maxLevel=3)
                d = (n - pts)[st[:, 0] == 1, 0] if st is not None else np.empty((0, 2))
                if len(d) == 0: dx.append(0.0); dy.append(0.0)
                else: dx.append(float(np.median(d[:, 0]))); dy.append(float(np.median(d[:, 1])))
        p = g
    return np.array(dx), np.array(dy)
