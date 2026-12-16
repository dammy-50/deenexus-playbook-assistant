from types import SimpleNamespace

import numpy as np
import pytest

from playbook_assistant.embeddings import EmbeddingError, FakeEmbedder, GeminiEmbedder
from playbook_assistant.llm import GeminiLLM


class ApiErr(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


class FakeModels:
    def __init__(self, dim, fail_codes=()):
        self.dim, self.fail_codes, self.calls = dim, list(fail_codes), []

    def embed_content(self, model, contents, config):
        self.calls.append((model, list(contents), config))
        if self.fail_codes:
            raise ApiErr(self.fail_codes.pop(0))
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=[float(len(t))] * self.dim) for t in contents]
        )


def _gemini(dim=8, fail_codes=(), sleeps=None):
    models = FakeModels(dim, fail_codes)
    emb = GeminiEmbedder(
        dim=dim, batch_size=64, client=SimpleNamespace(models=models),
        sleep=(sleeps.append if sleeps is not None else lambda s: None),
    )
    return emb, models


def test_fake_embedder_is_deterministic_and_similar_texts_closer():
    e = FakeEmbedder(dim=64)
    a, b, c = e.embed(
        ["handle missing values with median imputation", "missing values imputation",
         "plot the distribution of salaries"], task="document")
    assert np.allclose(e.embed(["missing values imputation"], task="query")[0], b)
    assert a @ b > a @ c


def test_gemini_embedder_batches_requests():
    emb, models = _gemini()
    out = emb.embed([f"t{i}" for i in range(130)], task="document")
    assert out.shape == (130, 8)
    assert [len(c[1]) for c in models.calls] == [64, 64, 2]
    assert models.calls[0][2]["task_type"] == "RETRIEVAL_DOCUMENT"


def test_gemini_embedder_uses_query_task_type():
    emb, models = _gemini()
    emb.embed(["what is overfitting?"], task="query")
    assert models.calls[0][2]["task_type"] == "RETRIEVAL_QUERY"


def test_embedder_retries_on_429():
    sleeps = []
    emb, models = _gemini(fail_codes=[429, 429], sleeps=sleeps)
    assert emb.embed(["x"], task="document").shape == (1, 8)
    assert len(models.calls) == 3
    assert sleeps == [5, 20]


def test_embedder_gives_up_after_three_retries():
    sleeps = []
    emb, models = _gemini(fail_codes=[429] * 5, sleeps=sleeps)
    with pytest.raises(EmbeddingError, match="rate") as info:
        emb.embed(["x"], task="document")
    assert "429" in str(info.value)
    assert len(models.calls) == 4
    assert sleeps == [5, 20, 60]


def test_embedder_does_not_retry_bad_request():
    emb, models = _gemini(fail_codes=[400])
    with pytest.raises(EmbeddingError):
        emb.embed(["x"], task="document")
    assert len(models.calls) == 1


def test_empty_input_returns_empty_matrix():
    emb, models = _gemini()
    assert emb.embed([], task="document").shape == (0, 8)
    assert models.calls == []


class FakeGenModels:
    def __init__(self, fail_codes):
        self.fail_codes, self.calls = list(fail_codes), 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.fail_codes:
            raise ApiErr(self.fail_codes.pop(0))
        return SimpleNamespace(text=" Use the median [1]. ")


def test_gemini_llm_retries_on_429():
    from playbook_assistant.llm import GeminiLLM

    sleeps, models = [], FakeGenModels([429, 503, 429])
    llm = GeminiLLM(client=SimpleNamespace(models=models), sleep=sleeps.append)
    assert llm.generate("sys", [{"role": "user", "content": "q"}]) == "Use the median [1]."
    assert models.calls == 4
    assert sleeps == [5, 20, 60]


def test_gemini_llm_gives_up_with_llm_error():
    from playbook_assistant.llm import GeminiLLM, LLMError

    models = FakeGenModels([429] * 5)
    llm = GeminiLLM(client=SimpleNamespace(models=models), sleep=lambda s: None)
    with pytest.raises(LLMError):
        llm.generate("sys", [{"role": "user", "content": "q"}])
    assert models.calls == 4


def test_gemini_llm_model_defaults_to_current_alias(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert GeminiLLM(client=object()).model == "gemini-flash-latest"


def test_gemini_llm_model_can_be_overridden_by_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-flash-lite-latest")
    assert GeminiLLM(client=object()).model == "gemini-flash-lite-latest"


def test_judge_uses_its_own_lighter_model_by_default(monkeypatch):
    from playbook_assistant.llm import gemini_judge

    monkeypatch.delenv("GEMINI_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-flash-latest")
    assert gemini_judge().model == "gemini-flash-lite-latest"
