from itertools import pairwise

from playbook_assistant.ingest import chunk_sections
from playbook_assistant.models import Section

PREFIX = "Guide > Clean the data\n"


def _section(text: str) -> Section:
    return Section("mini.html", "mini", ("Guide", "Clean the data"), text)


def _body(chunk) -> str:
    return chunk.text[len(PREFIX):]


def _long_text() -> str:
    paras = [(f"Paragraph {i} " + "word " * 100)[:480] for i in range(6)]
    return "\n\n".join(paras)


def test_short_section_is_one_chunk():
    chunks = chunk_sections([_section("Use median imputation for skewed columns.")])
    assert len(chunks) == 1
    assert _body(chunks[0]) == "Use median imputation for skewed columns."


def test_long_section_splits_on_paragraphs_with_overlap():
    text = _long_text()
    assert 2850 <= len(text) <= 3000
    chunks = chunk_sections([_section(text)], max_chars=1200, overlap=150)
    assert len(chunks) == 3
    assert all(len(_body(c)) <= 1200 for c in chunks)
    for a, b in pairwise(chunks):
        assert _body(b).startswith(_body(a)[-150:])


def test_overlong_paragraph_is_split_on_sentences():
    sentence = "Missing values need a plan before you model anything at all. "
    chunks = chunk_sections([_section(sentence * 60)], max_chars=1200, overlap=150)
    assert len(chunks) >= 3
    assert all(len(_body(c)) <= 1200 for c in chunks)


def test_chunk_ids_are_stable():
    s = [_section(_long_text())]
    assert [c.id for c in chunk_sections(s)] == [c.id for c in chunk_sections(s)]
    assert len({c.id for c in chunk_sections(s)}) == 3


def test_chunk_text_is_prefixed_with_heading_path():
    chunk = chunk_sections([_section("Use median imputation for skewed columns.")])[0]
    assert chunk.text.startswith(PREFIX)
    assert chunk.heading_path == ("Guide", "Clean the data")
    assert chunk.source == "mini.html"
