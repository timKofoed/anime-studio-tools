"""Shared helpers for the video-qa scripts: decode video/audio with ffmpeg into numpy."""
import json, subprocess, numpy as np

def probe(path):
    """Exact frame count (decoded), fps, size, durations of a video file."""
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                          "stream=codec_type,width,height,r_frame_rate,nb_read_frames,duration,start_time:format=duration",
                          "-of", "json", path], capture_output=True, text=True, check=True).stdout
    j = json.loads(out); v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    n, d = v["r_frame_rate"].split("/")
    return dict(width=int(v["width"]), height=int(v["height"]), fps=float(n) / float(d), fps_str=v["r_frame_rate"],
                frames=int(v.get("nb_read_frames", 0)), video_duration=float(v.get("duration", 0) or 0),
                audio=None if a is None else dict(start=float(a.get("start_time", 0) or 0), duration=float(a.get("duration", 0) or 0)),
                format_duration=float(j["format"].get("duration", 0)))

def gray_frames(path, w=320, h=180, region=None):
    """All frames as float32 gray (N,h,w). region='x,y,w,h' crops (in source pixels) before scaling."""
    vf = ("crop={2}:{3}:{0}:{1},".format(*region.split(",")) if region else "") + f"scale={w}:{h}:flags=area"
    b = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                       capture_output=True, check=True).stdout
    return np.frombuffer(b, np.uint8).reshape(-1, h, w).astype(np.float32)

def audio_mono(path, sr=16000, ss=None, t=None):
    cmd = ["ffmpeg", "-v", "error"] + (["-ss", str(ss)] if ss is not None else []) + (["-t", str(t)] if t is not None else [])
    cmd += ["-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)
