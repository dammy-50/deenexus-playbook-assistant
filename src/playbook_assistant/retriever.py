"""Embed a question, search the store, and drop near-duplicate passages.

The Python and Excel playbooks share a lot of text, so the raw top-k is often the
same paragraph twice. We over-fetch, then keep a passage only if its body is not
nearly identical (token Jaccard >= dedupe_threshold) to one already kept.
"""

from __future__ import annotations

import re

from . import config
from .embeddings import Embedder
from .models import Hit

_TOKEN = re.compile(r"\w+")


def _tokens(chunk_text: str) -> set[str]:
    body = chunk_text.split("\n", 1)[-1]
    return set(_TOKEN.findall(body.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


class Retriever:
    def __init__(self, store, embedder: Embedder, k: int = config.TOP_K,
                 dedupe_threshold: float = config.DEDUPE_THRESHOLD):
        self.store, self.embedder, self.k = store, embedder, k
        self.dedupe_threshold = dedupe_threshold

    def search(self, question: str) -> list[Hit]:
        if not question.strip():
            return []
        query = self.embedder.embed([question], task="query")[0]
        kept: list[tuple[Hit, set[str]]] = []
        for hit in self.store.search(query, k=self.k * 3):
            toks = _tokens(hit.chunk.text)
            if all(_jaccard(toks, t) < self.dedupe_threshold for _, t in kept):
                kept.append((hit, toks))
            if len(kept) == self.k:
                break
        return [h for h, _ in kept]
