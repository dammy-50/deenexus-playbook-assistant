import numpy as np
import pytest

from playbook_assistant.models import Chunk
from playbook_assistant.vectorstore import NumpyVectorStore


def _chunks():
    return [Chunk(cid, "s.html", ("H", cid), f"text {cid}") for cid in ("A", "B", "C")]


def _store():
    store = NumpyVectorStore(dim=3)
    store.add(_chunks(), np.array([[2.0, 0, 0], [0, 1.0, 0], [1.0, 1.0, 0]]))
    return store


def test_search_returns_nearest_by_cosine():
    hits = _store().search(np.array([1.0, 0, 0]), k=2)
    assert [h.chunk.id for h in hits] == ["A", "C"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(1 / np.sqrt(2))


def test_add_rejects_wrong_dim():
    with pytest.raises(ValueError):
        NumpyVectorStore(dim=3).add(_chunks(), np.zeros((3, 4)))


def test_add_rejects_count_mismatch():
    with pytest.raises(ValueError):
        NumpyVectorStore(dim=3).add(_chunks(), np.ones((2, 3)))


def test_save_load_roundtrip(tmp_path):
    store = _store()
    store.save(tmp_path / "index")
    loaded = NumpyVectorStore.load(tmp_path / "index")
    q = np.array([0.2, 1.0, 0])
    assert [(h.chunk, round(h.score, 6)) for h in loaded.search(q)] == [
        (h.chunk, round(h.score, 6)) for h in store.search(q)
    ]
    assert len(loaded) == 3


def test_search_k_larger_than_store():
    assert len(_store().search(np.array([1.0, 0, 0]), k=10)) == 3


def test_search_empty_store_returns_nothing():
    assert NumpyVectorStore(dim=3).search(np.array([1.0, 0, 0])) == []
