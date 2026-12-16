import json

from playbook_assistant.agent import Agent
from playbook_assistant.llm import FakeLLM


class SpyRetriever:
    def __init__(self, inner):
        self.inner, self.queries = inner, []

    def search(self, q):
        self.queries.append(q)
        return self.inner.search(q)


def route(tool, query):
    return json.dumps({"tool": tool, "query": query})


def test_follow_up_uses_memory(mini_retriever):
    spy = SpyRetriever(mini_retriever)
    llm = FakeLLM([
        route("search_playbooks", "what is missing data"),
        "Missing values are gaps in a column [1].",
        route("search_playbooks", "how to handle missing values"),
        "Use median imputation [1].",
    ])
    agent = Agent(spy, llm, min_score=0.0)
    agent.chat("s1", "what are missing values?")
    agent.chat("s1", "how do I deal with them?")
    assert "missing values" in spy.queries[-1]
    router_prompt = llm.calls[2][1][-1]["content"]
    assert "what are missing values?" in router_prompt
    assert "how do I deal with them?" in router_prompt


def test_quiz_tool_routes_on_quiz_intent(mini_retriever):
    llm = FakeLLM([route("quiz_me", "cleaning data"), "1. Why use the median? [1]"])
    result = Agent(mini_retriever, llm, min_score=0.0).chat("s1", "quiz me on cleaning")
    assert result.text.startswith("1. Why use the median?")
    assert len(llm.calls) == 2
    assert "quiz" in llm.calls[1][0].lower()
    assert result.citations


def test_find_lesson_lists_headings_without_second_llm_call(mini_retriever):
    llm = FakeLLM([route("find_lesson", "missing values")])
    result = Agent(mini_retriever, llm, min_score=0.0).chat("s1", "which lesson covers missing values?")
    assert "Guide > Clean the data > Missing values" in result.text
    assert len(llm.calls) == 1


def test_invalid_router_json_falls_back_to_search(mini_retriever):
    spy = SpyRetriever(mini_retriever)
    llm = FakeLLM(["not json at all", "Use the median [1]."])
    result = Agent(spy, llm, min_score=0.0).chat("s1", "handle missing values")
    assert spy.queries == ["handle missing values"]
    assert result.text == "Use the median [1]."


def test_memory_is_per_session_and_capped(mini_retriever):
    llm = FakeLLM([route("search_playbooks", "missing values"), "Median [1]."])
    agent = Agent(mini_retriever, llm, max_turns_memory=2, min_score=0.0)
    for _ in range(3):
        agent.chat("a", "missing values?")
    assert len(agent.history("a")) == 4
    assert agent.history("b") == []


def test_agent_evicts_oldest_session_beyond_cap(mini_retriever):
    llm = FakeLLM([route("search_playbooks", "missing values"), "Median [1]."])
    agent = Agent(mini_retriever, llm, min_score=0.0, max_sessions=2)
    for sid in ("a", "b", "c"):
        agent.chat(sid, "missing values?")
    assert agent.history("a") == []
    assert len(agent.history("c")) == 2
