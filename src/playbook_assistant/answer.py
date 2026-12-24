"""Grounded answers: retrieve, number the passages, ask the model to cite them."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .llm import LLM
from .retriever import Retriever

REFUSAL = "I couldn't find that in the DeeNexus playbooks."

SYSTEM_PROMPT = f"""You are the DeeNexus Playbook Assistant. You help learners on DeeNexus \
Academy courses (data analytics, machine learning and everyday AI).

Answer only from the numbered playbook passages you are given. After each claim, cite the \
passage it came from as [n]. Keep answers short, practical and in British English. If the \
passages do not contain the answer, reply with exactly: {REFUSAL}"""

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]


@dataclass
class Citation:
    source: str
    heading: str
    chunk_id: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False


def build_context(hits) -> str:
    return "\n\n".join(f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1))


def answer(question: str, retriever: Retriever, llm: LLM, min_score: float = config.MIN_SCORE,
           history: list[dict] | None = None, search_query: str | None = None) -> Answer:
    hits = [h for h in retriever.search(search_query or question) if h.score >= min_score]
    if not hits:
        return Answer(REFUSAL, [], refused=True)

    prompt = f"Playbook passages:\n\n{build_context(hits)}\n\nQuestion: {question}"
    reply = llm.generate(SYSTEM_PROMPT, [*(history or []), {"role": "user", "content": prompt}])
    if REFUSAL.rstrip(".").lower() in reply.lower():
        return Answer(REFUSAL, [], refused=True)

    def keep(m: re.Match) -> str:
        valid = [n for n in re.findall(r"\d+", m.group(1)) if 1 <= int(n) <= len(hits)]
        return f"[{', '.join(valid)}]" if valid else ""

    text = re.sub(r"\s+([.,;:])", r"\1", _CITE.sub(keep, reply)).strip()
    used = sorted({int(n) for group in _CITE.findall(text) for n in re.findall(r"\d+", group)})
    citations = [
        Citation(hits[n - 1].chunk.source, hits[n - 1].chunk.heading, hits[n - 1].chunk.id)
        for n in used
    ]
    return Answer(text, citations, refused=False)
