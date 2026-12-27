"""HTTP API: POST /ask and GET /health.

Run locally or in Docker with the factory, which loads the saved index and picks the
model from environment variables:

    uvicorn --factory playbook_assistant.api:create_app_from_env --port 7860
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, StringConstraints

from . import config
from .agent import Agent
from .embeddings import EmbeddingError
from .llm import LLMError

BUSY = "The AI service is busy. Please try again in a minute."

Question = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=config.MAX_QUESTION_CHARS)
]


class AskRequest(BaseModel):
    # Random IDs only (e.g. a UUID from the browser): a guessable ID like "demo" would let
    # one visitor read another's conversation memory.
    session_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{16,64}$")]
    question: Question


class CitationOut(BaseModel):
    source: str
    heading: str
    chunk_id: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    refused: bool


class RateLimiter:
    """Sliding one-minute window per client address. In-process: fine for one container."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now, hits = self.clock(), self._hits[key]
        while hits and now - hits[0] > 60:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return False
        hits.append(now)
        if len(self._hits) > 10_000:  # drop idle clients
            for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60]:
                del self._hits[k]
        return True


class DailyLimit:
    """At most `per_day` questions (UTC day) across all visitors.

    Kept in memory, so a restart starts the count again. It slows spending down; prepaid
    credit at the AI provider is what actually stops it.
    """

    def __init__(self, per_day: int, today=lambda: datetime.now(UTC).date().isoformat()):
        self.per_day, self.today = per_day, today
        self._day, self._count, self._lock = today(), 0, threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            if self.today() != self._day:
                self._day, self._count = self.today(), 0
            if self._count >= self.per_day:
                return False
            self._count += 1
            return True


def create_app(agent: Agent, chunk_count: int,
               rate_limit: int = config.RATE_LIMIT_PER_MINUTE,
               daily_limit: int | None = None,
               max_question_chars: int = config.MAX_QUESTION_CHARS,
               client_ip_header: str | None = None) -> FastAPI:
    """client_ip_header: set only behind a proxy that always overwrites that header.

    Otherwise a visitor could send it themselves and dodge the per-visitor limit.
    """
    app = FastAPI(title="DeeNexus Playbook Assistant")
    limiter = RateLimiter(rate_limit)
    day = DailyLimit(daily_limit) if daily_limit else None
    origin = os.environ.get("ALLOWED_ORIGIN")
    if origin:
        app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": chunk_count}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        if len(req.question) > max_question_chars:
            raise HTTPException(
                status_code=422,
                detail=f"Please keep your question to {max_question_chars} characters or fewer.",
            )
        client = request.client.host if request.client else "unknown"
        if client_ip_header:
            client = request.headers.get(client_ip_header) or client
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Too many questions. Please wait a minute.")
        if day and not day.allow():
            raise HTTPException(
                status_code=429,
                detail="The demo has reached its question limit for today. Please try tomorrow.",
            )
        try:
            result = agent.chat(req.session_id, req.question)
        except (LLMError, EmbeddingError) as exc:
            raise HTTPException(status_code=503, detail=BUSY) from exc
        return AskResponse(
            answer=result.text,
            citations=[CitationOut(**vars(c)) for c in result.citations],
            refused=result.refused,
        )

    return app


def _positive_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name)
    if not raw:
        return default
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{name} must be a whole number above 0, not {raw!r}")
    return int(raw)


def create_app_from_env() -> FastAPI:
    from .embeddings import GeminiEmbedder
    from .llm import ClaudeLLM, GeminiLLM
    from .retriever import Retriever
    from .vectorstore import NumpyVectorStore

    store = NumpyVectorStore.load(Path(os.environ.get("INDEX_DIR", "index")))
    # A person is waiting, so try once more after 2 s rather than the long batch schedule.
    quick = {"backoff": (2,), "timeout_ms": 20_000}
    llm = (ClaudeLLM() if os.environ.get("LLM_PROVIDER") == "claude"
           else GeminiLLM(max_output_tokens=_positive_int("MAX_OUTPUT_TOKENS", None), **quick))
    agent = Agent(Retriever(store, GeminiEmbedder(dim=store.dim, **quick)), llm)
    return create_app(
        agent,
        chunk_count=len(store),
        rate_limit=_positive_int("RATE_LIMIT_PER_MINUTE", config.RATE_LIMIT_PER_MINUTE),
        daily_limit=_positive_int("DAILY_LIMIT", None),
        max_question_chars=_positive_int("MAX_QUESTION_CHARS", config.MAX_QUESTION_CHARS),
        client_ip_header=os.environ.get("CLIENT_IP_HEADER") or None,
    )
