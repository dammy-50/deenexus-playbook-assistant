"""HTTP API: POST /ask and GET /health.

Run locally or in Docker with the factory, which loads the saved index and picks the
model from environment variables:

    uvicorn --factory playbook_assistant.api:create_app_from_env --port 7860
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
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


def create_app(agent: Agent, chunk_count: int,
               rate_limit: int = config.RATE_LIMIT_PER_MINUTE) -> FastAPI:
    app = FastAPI(title="DeeNexus Playbook Assistant")
    limiter = RateLimiter(rate_limit)
    origin = os.environ.get("ALLOWED_ORIGIN")
    if origin:
        app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "chunks": chunk_count}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            raise HTTPException(status_code=429, detail="Too many questions. Please wait a minute.")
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


def create_app_from_env() -> FastAPI:
    from .embeddings import GeminiEmbedder
    from .llm import ClaudeLLM, GeminiLLM
    from .retriever import Retriever
    from .vectorstore import NumpyVectorStore

    store = NumpyVectorStore.load(Path(os.environ.get("INDEX_DIR", "index")))
    llm = ClaudeLLM() if os.environ.get("LLM_PROVIDER") == "claude" else GeminiLLM()
    agent = Agent(Retriever(store, GeminiEmbedder(dim=store.dim)), llm)
    return create_app(agent, chunk_count=len(store))
