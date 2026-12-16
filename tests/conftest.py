from pathlib import Path

import pytest

from playbook_assistant.embeddings import FakeEmbedder
from playbook_assistant.ingest import chunk_sections, load_html
from playbook_assistant.retriever import Retriever
from playbook_assistant.vectorstore import NumpyVectorStore

FIXTURE = Path(__file__).parent / "fixtures" / "mini_playbook.html"


@pytest.fixture
def fake_embedder():
    return FakeEmbedder(dim=64)


@pytest.fixture
def mini_store(fake_embedder):
    chunks = chunk_sections(load_html(FIXTURE))
    store = NumpyVectorStore(dim=64)
    store.add(chunks, fake_embedder.embed([c.text for c in chunks], task="document"))
    return store


@pytest.fixture
def mini_retriever(mini_store, fake_embedder):
    return Retriever(mini_store, fake_embedder, k=3)
