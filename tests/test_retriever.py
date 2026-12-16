from playbook_assistant.models import Chunk
from playbook_assistant.retriever import Retriever
from playbook_assistant.vectorstore import NumpyVectorStore


def test_retriever_finds_cleaning_section(mini_retriever):
    hits = mini_retriever.search("how do I handle missing values")
    assert hits[0].chunk.heading_path[-1] == "Missing values"


def test_search_dedupes_near_duplicates(fake_embedder):
    body = "Remove duplicate rows before you count anything, or every total will be wrong."
    chunks = [
        Chunk("py", "playbook_python.html", ("Clean",), f"Clean\n{body}"),
        Chunk("xl", "playbook_excel.html", ("Clean",), f"Clean\n{body}"),
        Chunk("other", "ml.html", ("Split",), "Split\nKeep a test set aside before training."),
    ]
    store = NumpyVectorStore(dim=64)
    store.add(chunks, fake_embedder.embed([c.text for c in chunks], task="document"))
    hits = Retriever(store, fake_embedder, k=3).search("remove duplicate rows")
    ids = [h.chunk.id for h in hits]
    assert ids[0] in ("py", "xl")
    assert not {"py", "xl"} <= set(ids)
    assert "other" in ids


def test_search_blank_question_returns_nothing(mini_retriever):
    assert mini_retriever.search("   ") == []
