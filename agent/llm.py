"""Thin LLM client. The ONLY module that knows how the model is reached.

Speaks the OpenAI chat-completions protocol through the `openai` package, so any
OpenAI-compatible endpoint works (Gemini's OpenAI layer is the default).

Environment (read here only, never written anywhere):
    LLM_BASE_URL  default: Gemini's OpenAI-compatible endpoint
    LLM_API_KEY   required
    LLM_MODEL     default: gemini-3.8-flash
"""
from __future__ import annotations

import os
import random
import sys
import time
from dataclasses import dataclass, field

import openai

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Exact ID chosen from AI Studio's model list (2026-11-29). Override with LLM_MODEL.
DEFAULT_MODEL: str | None = "gemini-3.8-flash"

MAX_RETRIES = 6
BASE_DELAY_S = 2.0
MAX_DELAY_S = 60.0
TIMEOUT_S = 60.0  # per request; the SDK default (600 s) looks like a hang


class LLMConfigError(RuntimeError):
    pass


@dataclass
class LLMReply:
    message: dict                 # assistant message as a plain dict (role, content, tool_calls)
    usage: dict = field(default_factory=dict)  # prompt/completion/total tokens
    retries: int = 0


class LLM:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL
        self.model = model or os.environ.get("LLM_MODEL") or DEFAULT_MODEL
        api_key = os.environ.get("LLM_API_KEY")
        if not self.model:
            raise LLMConfigError("LLM_MODEL is not set (export the exact model ID from AI Studio).")
        if not api_key:
            raise LLMConfigError("LLM_API_KEY is not set (export it in your shell; never put it in a file).")
        # The SDK does its own retries; we disable them so backoff is ours and logged.
        self._client = openai.OpenAI(base_url=self.base_url, api_key=api_key, max_retries=0, timeout=TIMEOUT_S)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        kwargs = {"model": self.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        retries = 0
        while True:
            try:
                resp = self._client.chat.completions.create(**kwargs)
                break
            except openai.RateLimitError as e:  # HTTP 429
                if retries >= MAX_RETRIES:
                    raise
                delay = _retry_delay(e, retries)
                print(f"[llm] 429 rate limited by {self.base_url} (model {self.model}); "
                      f"retry {retries + 1}/{MAX_RETRIES} in {delay:.0f}s", file=sys.stderr, flush=True)
                time.sleep(delay)
                retries += 1
        msg = resp.choices[0].message
        out = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            out["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        u = resp.usage
        usage = {"prompt_tokens": getattr(u, "prompt_tokens", None),
                 "completion_tokens": getattr(u, "completion_tokens", None),
                 "total_tokens": getattr(u, "total_tokens", None)} if u else {}
        return LLMReply(message=out, usage=usage, retries=retries)


def _retry_delay(err: openai.RateLimitError, attempt: int) -> float:
    """Honour Retry-After if the server sends it, else exponential backoff with jitter."""
    try:
        ra = err.response.headers.get("retry-after")
        if ra:
            return min(float(ra), MAX_DELAY_S)
    except Exception:
        pass
    return min(BASE_DELAY_S * 2 ** attempt, MAX_DELAY_S) * (0.5 + random.random() / 2)
