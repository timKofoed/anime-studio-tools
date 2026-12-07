"""Tiny ElevenLabs REST helper. The key is read from ELEVENLABS_API_KEY and is never printed or logged."""
import json, os, sys, time
import requests

BASE = "https://api.elevenlabs.io"

def key():
    k = os.environ.get("ELEVENLABS_API_KEY")
    if not k:
        sys.exit("ELEVENLABS_API_KEY is not set (ask the owner to provide it; never paste it into chat logs or files)")
    return k

def scrub(text):
    k = os.environ.get("ELEVENLABS_API_KEY") or ""
    return text.replace(k, "[REDACTED]") if k else text

def call(method, path, retries=4, **kw):
    """One request at a time; retries 429 (system_busy) with backoff. Returns the response."""
    headers = kw.pop("headers", {}); headers["xi-api-key"] = key()
    for attempt in range(retries):
        try:
            r = requests.request(method, BASE + path, headers=headers, timeout=180, **kw)
        except requests.RequestException as e:
            if attempt == retries - 1:
                sys.exit(scrub(f"request failed: {e}"))
            time.sleep(3 * (attempt + 1)); continue
        if r.status_code == 429 and attempt < retries - 1:
            time.sleep(5 * (attempt + 1)); continue
        return r
    return r

def check(r):
    if r.status_code != 200:
        sys.exit(scrub(f"HTTP {r.status_code}: {r.text[:300]}"))
    return r

def log(path, rec):
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
