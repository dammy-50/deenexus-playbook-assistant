"""pgvector store on Postgres (Supabase), with the same add/search shape as NumpyVectorStore.

Scores are cosine similarity (1 - cosine distance), so results are directly comparable
with the from-scratch NumPy store.
"""

from __future__ import annotations

import os
import re

import numpy as np

from .models import Chunk, Hit

_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


class PgVectorStore:
    def __init__(self, dsn: str | None = None, dim: int = 768, table: str = "chunks", conn=None):
        if not _NAME.match(table):
            raise ValueError(f"Invalid table name: {table!r}")
        self.dim, self.table = dim, table
        if conn is None:
            import psycopg
            from pgvector.psycopg import register_vector

            conn = psycopg.connect(dsn or os.environ["DATABASE_URL"])
            register_vector(conn)
        self.conn = conn

    def create_schema(self, reset: bool = False) -> None:
        with self.conn.cursor() as cur:
            cur.execute("create extension if not exists vector")
            if reset:
                cur.execute(f"drop table if exists {self.table}")
            cur.execute(
                f"create table if not exists {self.table} (id text primary key, source text not null,"
                f" heading_path text[] not null, text text not null,"
                f" embedding vector({int(self.dim)}) not null)"
            )
            cur.execute(
                f"create index if not exists {self.table}_hnsw on {self.table}"
                f" using hnsw (embedding vector_cosine_ops)"
            )
        self.conn.commit()

    def __len__(self) -> int:
        with self.conn.cursor() as cur:
            cur.execute(f"select count(*) from {self.table}")
            return int(cur.fetchone()[0])

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        rows = [(c.id, c.source, list(c.heading_path), c.text, v) for c, v in zip(chunks, vectors)]
        with self.conn.cursor() as cur:
            cur.executemany(
                f"insert into {self.table} (id, source, heading_path, text, embedding)"
                f" values (%s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET"
                f" source = excluded.source, heading_path = excluded.heading_path,"
                f" text = excluded.text, embedding = excluded.embedding",
                rows,
            )
        self.conn.commit()

    def search(self, query: np.ndarray, k: int = 5) -> list[Hit]:
        q = np.asarray(query, dtype=np.float32)
        with self.conn.cursor() as cur:
            cur.execute(
                f"select id, source, heading_path, text, 1 - (embedding <=> %s) as score"
                f" from {self.table} order by embedding <=> %s limit %s",
                (q, q, k),
            )
            rows = cur.fetchall()
        return [Hit(Chunk(r[0], r[1], tuple(r[2]), r[3]), float(r[4])) for r in rows]
