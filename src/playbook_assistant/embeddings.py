"""Embedders: turn text into vectors.

GeminiEmbedder calls the Gemini API in batches and retries when rate-limited.
FakeEmbedder is a deterministic bag-of-words hash used by tests and CI, so the
whole pipeline can run with no network and no API key.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np

from . import config

Task = Literal["document", "query"]
_TASK_TYPES = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}
_RETRYABLE = {429, 500, 503}
_BACKOFF = (1, 2, 4)
_TOKEN = re.compile(r"[a-z0-9]+")


class EmbeddingError(Exception):
    """Raised when embeddings cannot be produced; the message is safe to show a user."""


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], task: Task) -> np.ndarray: ...


class FakeEmbedder:
    def __init__(self, dim: int = 64):
        self.dim = dim

    def embed(self, texts: list[str], task: Task) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in _TOKEN.findall(text.lower()):
                idx = int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim
                out[row, idx] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


class GeminiEmbedder:
    def __init__(
        self,
        model: str = config.EMBED_MODEL,
        dim: int = config.EMBED_DIM,
        batch_size: int = 64,
        client=None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model, self.dim, self.batch_size, self.sleep = model, dim, batch_size, sleep
        self._client = client

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        return self._client

    def _call(self, batch: list[str], task: Task):
        cfg = {"task_type": _TASK_TYPES[task], "output_dimensionality": self.dim}
        for attempt in range(len(_BACKOFF)):
            try:
                return self.client.models.embed_content(model=self.model, contents=batch, config=cfg)
            except Exception as exc:  # the SDK's APIError carries .code
                code = getattr(exc, "code", None)
                if code not in _RETRYABLE:
                    raise EmbeddingError(f"Embedding request failed: {exc}") from exc
                if attempt == len(_BACKOFF) - 1:
                    raise EmbeddingError(
                        "The embedding service is rate-limiting or unavailable; try again shortly."
                    ) from exc
                self.sleep(_BACKOFF[attempt])
        raise AssertionError("unreachable")

    def embed(self, texts: list[str], task: Task) -> np.ndarray:
        rows: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            resp = self._call(texts[start : start + self.batch_size], task)
            rows += [e.values for e in resp.embeddings]
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), self.dim)
