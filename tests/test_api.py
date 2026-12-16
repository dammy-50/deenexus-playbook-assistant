import json

from fastapi.testclient import TestClient

from playbook_assistant.agent import Agent
from playbook_assistant.api import BUSY, create_app
from playbook_assistant.llm import FakeLLM, LLMError


class BrokenLLM:
    def generate(self, system, messages):
        raise LLMError("429 from provider")


def _client(retriever, llm):
    return TestClient(create_app(Agent(retriever, llm, min_score=0.0), chunk_count=3))


def test_health(mini_retriever):
    r = _client(mini_retriever, FakeLLM("x")).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "chunks": 3}


def test_ask_returns_answer_and_citations(mini_retriever):
    llm = FakeLLM([json.dumps({"tool": "search_playbooks", "query": "missing values"}),
                   "Use the median [1]."])
    r = _client(mini_retriever, llm).post(
        "/ask", json={"session_id": "s1", "question": "how do I handle missing values?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Use the median [1]."
    assert body["refused"] is False
    assert body["citations"][0]["source"] == "mini_playbook.html"


def test_ask_rejects_empty_and_oversized(mini_retriever):
    client = _client(mini_retriever, FakeLLM("x"))
    assert client.post("/ask", json={"session_id": "s", "question": ""}).status_code == 422
    assert client.post("/ask", json={"session_id": "s", "question": "   "}).status_code == 422
    big = "a" * 2001
    assert client.post("/ask", json={"session_id": "s", "question": big}).status_code == 422
    assert client.post("/ask", json={"session_id": "s", "question": "a" * 2000}).status_code == 200


def test_api_returns_503_on_llm_error(mini_retriever):
    r = _client(mini_retriever, BrokenLLM()).post(
        "/ask", json={"session_id": "s", "question": "missing values?"})
    assert r.status_code == 503
    assert r.json()["detail"] == BUSY == "The AI service is busy. Please try again in a minute."


def test_app_from_env_serves_health_without_api_keys(tmp_path, monkeypatch, mini_store):
    from playbook_assistant.api import create_app_from_env

    mini_store.save(tmp_path / "index")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    r = TestClient(create_app_from_env()).get("/health")
    assert r.status_code == 200
    assert r.json()["chunks"] == 3
