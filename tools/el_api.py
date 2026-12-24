"""Tiny ElevenLabs REST helper. The key is read from ELEVENLABS_API_KEY and is never printed or logged."""
import json, os, sys, time
import requests

BASE = "https://api.elevenlabs.io"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

def key():
    k = os.environ.get("ELEVENLABS_API_KEY")
    if not k:
        sys.exit("ELEVENLABS_API_KEY is not set (ask the owner to provide it; never paste it into chat logs or files)")
    return k

def scrub(text):
    k = os.environ.get("ELEVENLABS_API_KEY") or ""
    return text.replace(k, "[REDACTED]") if k else text

def _retry_delay(attempt, status_code=None, headers=None, backoff=2.0):
    if headers:
        ra = headers.get("Retry-After")
        if ra is not None:
            try:
                return max(0.0, min(float(ra), 30.0))
            except ValueError:
                pass
    base = 5.0 if status_code == 429 else backoff
    return base * (2 ** attempt)

def call(method, path, retries=4, backoff=2.0, **kw):
    """One request at a time; retries 429, transient 5xx, and network errors with exponential backoff. Returns the response."""
    headers = dict(kw.pop("headers", {})); headers["xi-api-key"] = key()
    r = None
    for attempt in range(retries):
        try:
            r = requests.request(method, BASE + path, headers=headers, timeout=180, **kw)
        except requests.RequestException as e:
            if attempt == retries - 1:
                sys.exit(scrub(f"request failed: {e}"))
            time.sleep(_retry_delay(attempt, backoff=backoff)); continue
        if r.status_code in RETRYABLE_STATUS and attempt < retries - 1:
            time.sleep(_retry_delay(attempt, status_code=r.status_code, headers=getattr(r, "headers", None), backoff=backoff)); continue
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
