"""Language-model wrappers behind one small interface: generate(system, messages) -> str.

messages are [{"role": "user" | "assistant", "content": str}, ...].
GeminiLLM is the default (free tier); ClaudeLLM is optional; FakeLLM is for tests.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from . import config
from .retry import BACKOFF, call_with_retry


class LLMError(Exception):
    """The model service failed or refused; callers show a friendly message."""


class LLM(Protocol):
    def generate(self, system: str, messages: list[dict]) -> str: ...


class FakeLLM:
    def __init__(self, reply: str | list[str]):
        self.replies = [reply] if isinstance(reply, str) else list(reply)
        self.calls: list[tuple[str, list[dict]]] = []

    def generate(self, system: str, messages: list[dict]) -> str:
        self.calls.append((system, [dict(m) for m in messages]))
        return self.replies[min(len(self.calls), len(self.replies)) - 1]


class GeminiLLM:
    def __init__(self, model: str | None = None, client=None,
                 sleep: Callable[[float], None] = time.sleep,
                 backoff: Sequence[float] = BACKOFF, max_output_tokens: int | None = None,
                 timeout_ms: int | None = None):
        self.backoff, self.timeout_ms = backoff, timeout_ms
        self.max_output_tokens = max_output_tokens
        self.model = model or os.environ.get("GEMINI_MODEL") or config.GEN_MODEL
        self._client, self.sleep = client, sleep

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=os.environ.get("GEMINI_API_KEY"),
                http_options={"timeout": self.timeout_ms} if self.timeout_ms else None,
            )
        return self._client

    def generate(self, system: str, messages: list[dict]) -> str:
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user",
             "parts": [{"text": m["content"]}]}
            for m in messages
        ]
        cfg: dict = {"system_instruction": system}
        if self.max_output_tokens:
            cfg["max_output_tokens"] = self.max_output_tokens
        try:
            resp = call_with_retry(
                lambda: self.client.models.generate_content(
                    model=self.model, contents=contents, config=cfg
                ),
                self.sleep,
                self.backoff,
            )
        except Exception as exc:  # google.genai.errors.APIError and network errors
            raise LLMError(f"Gemini request failed: {exc}") from exc
        return (resp.text or "").strip()


def gemini_judge() -> GeminiLLM:
    """The evaluation judge: a separate, stronger model than the one that answers."""
    return GeminiLLM(model=os.environ.get("GEMINI_JUDGE_MODEL") or config.JUDGE_MODEL)


class ClaudeLLM:
    """Claude via the official SDK, with server-side refusal fallbacks enabled."""

    def __init__(self, model: str = config.CLAUDE_MODEL, client=None):
        self.model, self._client = model, client

    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def generate(self, system: str, messages: list[dict]) -> str:
        import anthropic

        try:
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=system,
                messages=messages,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude is rate-limiting requests.") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude returned HTTP {exc.status_code}.") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach Claude.") from exc
        if resp.stop_reason == "refusal":
            raise LLMError("Claude declined this request.")
        return "".join(b.text for b in resp.content if b.type == "text").strip()
