"""A small vector store written from scratch: cosine similarity with NumPy.

Vectors are L2-normalised once when added, so a search is a single matrix-vector
product followed by a partial sort for the top k. Good to tens of thousands of
chunks, which is far more than the playbooks need.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .models import Chunk, Hit


def _normalise(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1.0, norms)


class NumpyVectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, _normalise(vectors)])

    def search(self, query: np.ndarray, k: int = 5) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ _normalise(np.asarray(query, dtype=np.float32))
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [Hit(self.chunks[i], float(scores[i])) for i in top]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path / "vectors.npz", vectors=self.vectors)
        meta = {"dim": self.dim, "chunks": [asdict(c) for c in self.chunks]}
        (path / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> NumpyVectorStore:
        path = Path(path)
        meta = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        store = cls(meta["dim"])
        store.chunks = [
            Chunk(c["id"], c["source"], tuple(c["heading_path"]), c["text"]) for c in meta["chunks"]
        ]
        store.vectors = np.load(path / "vectors.npz")["vectors"]
        return store
