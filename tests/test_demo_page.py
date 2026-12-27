"""The demo page only shows saved answers, so these checks guard what it claims."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GROUPS = json.loads((ROOT / "docs/examples.json").read_text(encoding="utf-8"))
ITEMS = [item for group in GROUPS for item in group["items"]]
QUESTIONS = {
    q["id"]: q
    for q in map(json.loads, (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines())
}


def test_every_question_is_word_for_word_from_the_test_set():
    assert len(ITEMS) == len({i["id"] for i in ITEMS}) == 16
    for item in ITEMS:
        assert item["question"] == QUESTIONS[item["id"]]["question"]


def test_every_cited_number_has_a_source_with_a_known_book_name():
    script = (ROOT / "docs/demo.js").read_text(encoding="utf-8")
    for item in ITEMS:
        groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", item["answer"])
        cited = {int(n) for group in groups for n in group.split(",")}
        listed = [n for c in item["citations"] for n in c["numbers"]]
        assert sorted(listed) == sorted(cited), item["id"]
        for citation in item["citations"]:
            assert citation["books"]
            assert all(f'"{book}"' in script for book in citation["books"])


def test_the_page_shows_refusals_and_every_miss():
    assert sum(i["refused"] for i in ITEMS) == 2
    assert {i["id"] for i in ITEMS if i["found"] is False} == {"informal-2", "informal-5"}
    assert {i["id"] for i in ITEMS if i["backed"] not in (None, 1)} == {"informal-2"}


def test_pidgin_questions_come_with_an_english_meaning():
    for item in ITEMS:
        assert bool(item["meaning"]) == item["id"].startswith("informal"), item["id"]


def test_the_page_calls_no_outside_service():
    page = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert "connect-src 'self';" in page
    assert "<form" not in page and "<textarea" not in page
    assert "http" not in (ROOT / "docs/demo.js").read_text(encoding="utf-8")
