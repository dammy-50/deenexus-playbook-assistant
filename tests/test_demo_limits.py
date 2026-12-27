"""Settings the public demo relies on: spending brakes, visitor identity and quick failure."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from playbook_assistant.agent import Agent
from playbook_assistant.api import DailyLimit, create_app, create_app_from_env
from playbook_assistant.embeddings import EmbeddingError, GeminiEmbedder
from playbook_assistant.llm import FakeLLM, GeminiLLM, LLMError

SID = "3f2b8c1e-5d4a-4e7b-9c1d-2a6f8e0b7c45"


def _client(retriever, **options):
    agent = Agent(retriever, FakeLLM("Use the median [1]."), min_score=0.0)
    return TestClient(create_app(agent, chunk_count=3, **options))


def _ask(client, question="missing values?", **headers):
    return client.post("/ask", json={"session_id": SID, "question": question}, headers=headers)


def test_daily_limit_covers_all_visitors(mini_retriever):
    client = _client(mini_retriever, daily_limit=2, client_ip_header="cf-connecting-ip")
    replies = [_ask(client, **{"CF-Connecting-IP": f"10.0.0.{i}"}) for i in range(3)]
    assert [r.status_code for r in replies] == [200, 200, 429]
    assert "today" in replies[-1].json()["detail"]


def test_daily_limit_resets_next_day():
    day = ["2026-12-27"]
    limit = DailyLimit(1, today=lambda: day[0])
    assert [limit.allow(), limit.allow()] == [True, False]
    day[0] = "2026-12-28"
    assert limit.allow() is True


def test_rejected_questions_do_not_use_up_the_day(mini_retriever):
    client = _client(mini_retriever, rate_limit=1, daily_limit=2, max_question_chars=20,
                     client_ip_header="cf-connecting-ip")
    a, b = {"CF-Connecting-IP": "10.0.0.1"}, {"CF-Connecting-IP": "10.0.0.2"}
    assert _ask(client, "x" * 21, **a).status_code == 422
    assert _ask(client, **a).status_code == 200
    assert _ask(client, **a).status_code == 429  # this visitor's minute, not the day
    assert _ask(client, **b).status_code == 200


def test_visitors_behind_a_proxy_are_counted_separately(mini_retriever):
    client = _client(mini_retriever, rate_limit=1, client_ip_header="cf-connecting-ip")
    codes = [_ask(client, **{"CF-Connecting-IP": ip}).status_code
             for ip in ("10.0.0.1", "10.0.0.2", "10.0.0.1")]
    assert codes == [200, 200, 429]


def test_address_header_is_ignored_unless_switched_on(mini_retriever):
    client = _client(mini_retriever, rate_limit=1)
    codes = [_ask(client, **{"CF-Connecting-IP": ip}).status_code for ip in ("10.0.0.1", "10.0.0.2")]
    assert codes == [200, 429]


def test_question_length_can_be_shortened(mini_retriever):
    client = _client(mini_retriever, max_question_chars=20)
    assert _ask(client, "x" * 20).status_code == 200
    reply = _ask(client, "x" * 21)
    assert reply.status_code == 422
    assert "20 characters" in reply.json()["detail"]


class _Busy(Exception):
    code = 503


class _BusyModels:
    def __init__(self):
        self.calls, self.configs = 0, []

    def generate_content(self, **kw):
        self.calls += 1
        self.configs.append(kw["config"])
        raise _Busy("busy")

    def embed_content(self, **kw):
        self.calls += 1
        raise _Busy("busy")


def test_shorter_retry_schedule_fails_quickly():
    for build, run, error in (
        (GeminiLLM, lambda x: x.generate("s", [{"role": "user", "content": "q"}]), LLMError),
        (GeminiEmbedder, lambda x: x.embed(["q"], task="query"), EmbeddingError),
    ):
        models, sleeps = _BusyModels(), []
        obj = build(client=SimpleNamespace(models=models), sleep=sleeps.append, backoff=(2,))
        with pytest.raises(error):
            run(obj)
        assert (models.calls, sleeps) == (2, [2])


def test_answer_length_cap_is_sent_only_when_set():
    for cap, expected in ((None, None), (1500, 1500)):
        models = _BusyModels()
        llm = GeminiLLM(client=SimpleNamespace(models=models), backoff=(), max_output_tokens=cap)
        with pytest.raises(LLMError):
            llm.generate("s", [{"role": "user", "content": "q"}])
        assert models.configs[0].get("max_output_tokens") == expected


def test_demo_settings_are_read_from_the_environment(tmp_path, monkeypatch, mini_store):
    mini_store.save(tmp_path / "index")
    for key, value in {"INDEX_DIR": str(tmp_path / "index"), "MAX_QUESTION_CHARS": "20",
                       "RATE_LIMIT_PER_MINUTE": "1", "DAILY_LIMIT": "100",
                       "CLIENT_IP_HEADER": "cf-connecting-ip"}.items():
        monkeypatch.setenv(key, value)
    reply = _ask(TestClient(create_app_from_env()), "x" * 21)
    assert reply.status_code == 422


@pytest.mark.parametrize("value", ["0", "-5", "lots"])
def test_bad_limit_stops_the_server_starting(tmp_path, monkeypatch, mini_store, value):
    mini_store.save(tmp_path / "index")
    monkeypatch.setenv("INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("DAILY_LIMIT", value)
    with pytest.raises(ValueError, match="DAILY_LIMIT"):
        create_app_from_env()
