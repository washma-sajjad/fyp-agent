"""One JSONL log per run: logs/<run_id>.jsonl.

Every line is {"ts", "event", ...}. Events used: run_start, llm_call (model, token
counts), tool_call, tool_result, command (HTTP request / shell command),
download (path, sha256), code_change, checkpoint, run_end.
Secrets are never logged: values of keys that look like credentials are masked.

run_start carries `code`: the git sha, branch, dirty flag and a digest of the
uncommitted diff. Two runs of the same model can only be compared as repeats of
one another if their `code` fields are equal; otherwise a difference in their
results is a change to the agent, not variance in it.
"""
from __future__ import annotations

import functools
import hashlib
import json
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"
_SECRET_HINTS = ("key", "token", "secret", "password", "authorization")


def _git(*args: str) -> str | None:
    """Run a read-only git command in ROOT; None if it fails or git is absent."""
    try:
        p = subprocess.run(("git", "-C", str(ROOT), *args),
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


@functools.cache
def code_version() -> dict:
    """The exact code state of this run, so a later diff in results can be told
    apart from a change we made ourselves.

    `sha` alone is not enough while the tree is dirty: every run between two
    commits reports the same sha. `dirty_digest` fingerprints the uncommitted
    diff as well, so two runs agree on code state iff these fields agree.
    """
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        return {"sha": None, "branch": None, "dirty": None, "dirty_digest": None}
    status = _git("status", "--porcelain")
    dirty = None if status is None else bool(status)
    digest = None
    if dirty:
        diff = _git("diff", "HEAD")
        if diff is not None:
            digest = hashlib.sha256(diff.encode("utf-8", "replace")).hexdigest()[:12]
    return {"sha": sha[:12], "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": dirty, "dirty_digest": digest}


def _scrub(obj):
    if isinstance(obj, dict):
        return {k: ("***" if any(h in k.lower() for h in _SECRET_HINTS) else _scrub(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


class RunLog:
    def __init__(self, model: str | None = None, base_url: str | None = None, tag: str = "run"):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_id = f"{stamp}_{tag}_{uuid.uuid4().hex[:6]}"
        LOG_DIR.mkdir(exist_ok=True)
        self.path = LOG_DIR / f"{self.run_id}.jsonl"
        self.tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.event("run_start", run_id=self.run_id, model=model, base_url=base_url,
                   code=code_version())

    def event(self, event: str, **fields) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event}
        rec.update(_scrub(fields))
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def llm_call(self, model: str, usage: dict, retries: int = 0) -> None:
        for k in self.tokens:
            self.tokens[k] += usage.get(k) or 0
        self.event("llm_call", model=model, usage=usage, retries=retries)

    def close(self, **fields) -> None:
        self.event("run_end", tokens_total=self.tokens, **fields)


class NullLog(RunLog):
    """Used when a tool runs without a caller-provided log (e.g. in unit tests)."""
    def __init__(self):  # noqa: D401 - no file
        self.run_id, self.path, self.tokens = "null", None, {}

    def event(self, event: str, **fields) -> None:
        pass


def timer():
    t0 = time.monotonic()
    return lambda: round(time.monotonic() - t0, 3)
