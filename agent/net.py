"""Logged HTTP helpers (stdlib only). Downloads are written as inert bytes:
never executed, never unpickled, never unzipped; mode 0o444."""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

from .runlog import RunLog, timer

UA = "fyp-faire-curation-agent/0.1"
CHUNK = 1 << 20


class HTTPError(RuntimeError):
    def __init__(self, url: str, status: int | None, msg: str):
        super().__init__(f"{status} {url}: {msg}")
        self.url, self.status = url, status


def _request(url: str, accept: str | None = None, method: str = "GET"):
    headers = {"User-Agent": UA}
    if accept:
        headers["Accept"] = accept
    if "api.github.com" in url and os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    return urllib.request.Request(url, headers=headers, method=method)


def get_json(url: str, log: RunLog, accept: str = "application/json", timeout: int = 30):
    t = timer()
    try:
        with urllib.request.urlopen(_request(url, accept), timeout=timeout) as r:
            body = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        log.event("command", kind="http", method="GET", url=url, status=e.code, seconds=t())
        reason = e.reason
        if e.code in (403, 429) and "api.github.com" in url and e.headers.get("x-ratelimit-remaining") == "0":
            reason = ("GitHub API rate limit exceeded (60 requests/hour without a token); "
                      "export GITHUB_TOKEN to raise it to 5,000/hour")
        raise HTTPError(url, e.code, reason) from None
    except urllib.error.URLError as e:
        log.event("command", kind="http", method="GET", url=url, status=None, error=str(e.reason), seconds=t())
        raise HTTPError(url, None, str(e.reason)) from None
    log.event("command", kind="http", method="GET", url=url, status=status, bytes=len(body), seconds=t())
    return json.loads(body)


def get_text(url: str, log: RunLog, accept: str | None = None, timeout: int = 30) -> str:
    t = timer()
    try:
        with urllib.request.urlopen(_request(url, accept), timeout=timeout) as r:
            body = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        log.event("command", kind="http", method="GET", url=url, status=e.code, seconds=t())
        raise HTTPError(url, e.code, e.reason) from None
    log.event("command", kind="http", method="GET", url=url, status=status, bytes=len(body), seconds=t())
    return body.decode("utf-8", errors="replace")


def download(url: str, dest: Path, log: RunLog, max_bytes: int, timeout: int = 120) -> dict:
    """Stream url -> dest, hashing as we go. Aborts (and deletes) past max_bytes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    h, n, t = hashlib.sha256(), 0, timer()
    try:
        with urllib.request.urlopen(_request(url), timeout=timeout) as r, part.open("wb") as f:
            while chunk := r.read(CHUNK):
                n += len(chunk)
                if n > max_bytes:
                    raise HTTPError(url, r.status, f"exceeds size cap {max_bytes} bytes")
                h.update(chunk)
                f.write(chunk)
    except Exception as e:
        part.unlink(missing_ok=True)
        log.event("download", url=url, path=str(dest), ok=False, error=str(e), seconds=t())
        return {"url": url, "path": None, "sha256": None, "bytes": n, "ok": False, "error": str(e)}
    part.replace(dest)
    os.chmod(dest, 0o444)  # read-only, never executable
    rec = {"url": url, "path": str(dest), "sha256": h.hexdigest(), "bytes": n, "ok": True}
    log.event("download", seconds=t(), **rec)
    return rec
