from playbook_assistant.answer import REFUSAL, answer
from playbook_assistant.llm import FakeLLM


def test_answer_includes_citations_for_used_chunks(mini_retriever):
    llm = FakeLLM("Use median imputation for skewed columns [1].")
    result = answer("how do I handle missing values", mini_retriever, llm, min_score=0.0)
    assert not result.refused
    assert result.text == "Use median imputation for skewed columns [1]."
    assert len(result.citations) == 1
    c = result.citations[0]
    assert c.source == "mini_playbook.html"
    assert c.heading.endswith("Missing values")


def test_answer_passes_numbered_context_to_llm(mini_retriever):
    llm = FakeLLM("ok [1]")
    answer("how do I handle missing values", mini_retriever, llm, min_score=0.0)
    system, messages = llm.calls[0]
    assert "[1]" in messages[-1]["content"]
    assert "median imputation" in messages[-1]["content"]
    assert "only" in system.lower()


def test_answer_refuses_below_threshold(mini_retriever):
    llm = FakeLLM("should never be used")
    result = answer("what is the capital of France", mini_retriever, llm, min_score=0.99)
    assert result.refused
    assert result.text == REFUSAL == "I couldn't find that in the DeeNexus playbooks."
    assert result.citations == []
    assert llm.calls == []


def test_answer_drops_citation_numbers_not_in_context(mini_retriever):
    llm = FakeLLM("Use the median [1] and see appendix [7].")
    result = answer("how do I handle missing values", mini_retriever, llm, min_score=0.0)
    assert "[7]" not in result.text
    assert [c.chunk_id for c in result.citations] == [mini_retriever.search(
        "how do I handle missing values")[0].chunk.id]


def test_model_saying_not_found_is_marked_refused(mini_retriever):
    llm = FakeLLM("I couldn't find that in the DeeNexus playbooks.")
    result = answer("how do I handle missing values", mini_retriever, llm, min_score=0.0)
    assert result.refused
    assert result.citations == []


def test_grouped_citations_are_counted_and_invalid_numbers_dropped(mini_retriever):
    llm = FakeLLM("Use the median [1, 2]. Check the error [1, 7]. Not here [8, 9].")
    result = answer("how do I handle missing values", mini_retriever, llm, min_score=0.0)
    assert result.text == "Use the median [1, 2]. Check the error [1]. Not here."
    assert len(result.citations) == 2
