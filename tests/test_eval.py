import pytest

from playbook_assistant.evaluate import (
    faithfulness,
    hit_at_k,
    missing_gold,
    refusal_accuracy,
    run_eval,
)
from playbook_assistant.llm import FakeLLM


def test_hit_at_k():
    results = [["Guide > Clean > Missing values", "x"], ["a", "b"], ["b", "Explore the data"]]
    gold = [["missing values"], ["Explore the data"], ["explore the data"]]
    assert hit_at_k(results, gold, k=2) == pytest.approx(2 / 3)
    assert hit_at_k(results, gold, k=1) == pytest.approx(1 / 3)


def test_hit_at_k_skips_items_without_gold():
    assert hit_at_k([["a"], ["b"]], [["a"], []], k=1) == 1.0


def test_out_of_scope_items_count_as_correct_when_refused():
    tags = ["out_of_scope", "out_of_scope", "core"]
    refused = [True, False, False]
    assert refusal_accuracy(tags, refused) == pytest.approx(2 / 3)


def test_faithfulness_averages_judge_fractions():
    judge = FakeLLM(['{"supported": 2, "total": 2}', '{"supported": 1, "total": 2}'])
    assert faithfulness(["a [1]", "b [1]"], ["ctx", "ctx"], judge) == pytest.approx(0.75)


def test_faithfulness_ignores_unparseable_judge_replies():
    judge = FakeLLM(["no idea", '{"supported": 1, "total": 1}'])
    assert faithfulness(["a", "b"], ["c", "c"], judge) == pytest.approx(1.0)


def test_report_breaks_down_by_tag(mini_retriever):
    items = [
        {"id": "q1", "question": "how do I handle missing values", "tag": "core",
         "gold_headings": ["Missing values"]},
        {"id": "q2", "question": "what is the capital of France", "tag": "out_of_scope",
         "gold_headings": []},
    ]
    llm = FakeLLM("Use the median [1].")
    judge = FakeLLM('{"supported": 1, "total": 1}')
    report = run_eval(items, mini_retriever, llm, judge=judge, min_score=0.0)
    assert set(report["by_tag"]) == {"core", "out_of_scope"}
    assert report["overall"]["n"] == 2
    assert report["by_tag"]["core"]["hit@1"] == 1.0
    assert report["by_tag"]["core"]["faithfulness"] == 1.0
    assert "p50_ms" in report["overall"] and "p95_ms" in report["overall"]
    assert len(report["items"]) == 2


def test_missing_gold_reports_headings_not_in_index():
    items = [{"id": "q1", "gold_headings": ["Missing values"]},
             {"id": "q2", "gold_headings": ["Not a real heading"]},
             {"id": "q3", "gold_headings": []}]
    headings = ["Guide > Clean the data > Missing values"]
    assert missing_gold(items, headings) == [("q2", "Not a real heading")]
