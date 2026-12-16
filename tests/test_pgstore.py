import os

import numpy as np
import pytest

from playbook_assistant.models import Chunk
from playbook_assistant.pgstore import PgVectorStore


class FakeCursor:
    def __init__(self, rows):
        self.rows, self.executed = rows, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def executemany(self, sql, seq):
        self.executed.append((sql, list(seq)))

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return (len(self.rows),)


class FakeConn:
    def __init__(self, rows=()):
        self.cur = FakeCursor(list(rows))
        self.commits = 0

    def cursor(self):
        return self.cur

    def commit(self):
        self.commits += 1


def test_search_maps_rows_to_hits():
    conn = FakeConn([("a1", "ml.html", ["Guide", "Split"], "Guide > Split\nKeep a test set.", 0.91)])
    hits = PgVectorStore(dim=3, conn=conn).search(np.array([1.0, 0, 0]), k=2)
    assert hits[0].chunk == Chunk("a1", "ml.html", ("Guide", "Split"), "Guide > Split\nKeep a test set.")
    assert hits[0].score == pytest.approx(0.91)
    sql, params = conn.cur.executed[-1]
    assert "<=>" in sql and params[-1] == 2


def test_add_upserts_and_commits():
    conn = FakeConn()
    store = PgVectorStore(dim=2, conn=conn)
    store.add([Chunk("x", "s", ("H",), "t")], np.array([[1.0, 2.0]]))
    sql, rows = conn.cur.executed[-1]
    assert "ON CONFLICT" in sql and rows[0][0] == "x"
    assert conn.commits == 1


def test_add_rejects_wrong_dim():
    with pytest.raises(ValueError):
        PgVectorStore(dim=3, conn=FakeConn()).add([Chunk("x", "s", ("H",), "t")], np.ones((1, 2)))


@pytest.mark.skipif(not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL")
def test_pg_matches_numpy_top1(mini_store, fake_embedder):
    store = PgVectorStore(os.environ["DATABASE_URL"], dim=64, table="chunks_test")
    store.create_schema(reset=True)
    store.add(mini_store.chunks, mini_store.vectors)
    for q in ["missing values", "explore distributions", "clean the data", "median", "questions"]:
        v = fake_embedder.embed([q], task="query")[0]
        assert store.search(v, 1)[0].chunk.id == mini_store.search(v, 1)[0].chunk.id
