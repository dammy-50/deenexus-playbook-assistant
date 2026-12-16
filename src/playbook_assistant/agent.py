"""A small tool-using agent over the playbooks.

Each turn makes one cheap routing call: the model reads the recent conversation and
returns JSON naming a tool and a standalone search query (so "how do I prevent it?"
becomes "how to prevent overfitting"). Then the chosen tool runs:

- search_playbooks: grounded, cited answer
- find_lesson: which playbook sections cover a topic (no second model call)
- quiz_me: a short quiz written only from retrieved passages
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict, deque

from . import config
from .answer import REFUSAL, Answer, Citation, answer, build_context
from .llm import LLM

TOOLS = ("search_playbooks", "find_lesson", "quiz_me")

ROUTER_PROMPT = """You route messages for a study assistant over the DeeNexus playbooks.
Tools:
- search_playbooks: answer a question from the playbooks (default)
- find_lesson: the learner asks where/which lesson or section covers a topic
- quiz_me: the learner asks to be quizzed or tested
Rewrite the latest message as a standalone search query, resolving words like "it" or \
"them" from the conversation. Reply with JSON only: {"tool": "...", "query": "..."}"""

QUIZ_PROMPT = """Write a short quiz for a learner using only the numbered playbook passages.
Write {n} questions, each followed by its answer and a citation like [1]. British English."""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


class Agent:
    def __init__(self, retriever, llm: LLM, max_turns_memory: int = 6,
                 min_score: float = config.MIN_SCORE, max_sessions: int = config.MAX_SESSIONS):
        self.retriever, self.llm, self.min_score = retriever, llm, min_score
        self.max_turns_memory, self.max_sessions = max_turns_memory, max_sessions
        self._memory: OrderedDict[str, deque] = OrderedDict()

    def history(self, session_id: str) -> list[dict]:
        return list(self._memory.get(session_id, []))

    def _route(self, history: list[dict], message: str) -> tuple[str, str]:
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
        prompt = f"Conversation so far:\n{convo or '(none)'}\n\nLatest message: {message}"
        raw = self.llm.generate(ROUTER_PROMPT, [{"role": "user", "content": prompt}])
        try:
            data = json.loads(_JSON.search(raw).group(0))
            tool, query = data.get("tool"), str(data.get("query") or "").strip()
        except (AttributeError, ValueError, TypeError):
            return "search_playbooks", message
        return (tool if tool in TOOLS else "search_playbooks"), (query or message)

    def find_lesson(self, topic: str) -> list[str]:
        hits = [h for h in self.retriever.search(topic) if h.score >= self.min_score]
        return list(dict.fromkeys(f"{h.chunk.heading} ({h.chunk.source})" for h in hits))

    def quiz_me(self, topic: str, n: int = 3) -> Answer:
        hits = [h for h in self.retriever.search(topic) if h.score >= self.min_score]
        if not hits:
            return Answer(REFUSAL, [], refused=True)
        prompt = f"Playbook passages:\n\n{build_context(hits)}\n\nTopic: {topic}"
        text = self.llm.generate(QUIZ_PROMPT.format(n=n), [{"role": "user", "content": prompt}])
        cites = [Citation(h.chunk.source, h.chunk.heading, h.chunk.id) for h in hits]
        return Answer(text.strip(), cites)

    def chat(self, session_id: str, message: str) -> Answer:
        history = self.history(session_id)
        tool, query = self._route(history, message)
        if tool == "find_lesson":
            places = self.find_lesson(query)
            result = (Answer("You'll find this in:\n" + "\n".join(f"- {p}" for p in places))
                      if places else Answer(REFUSAL, [], refused=True))
        elif tool == "quiz_me":
            result = self.quiz_me(query)
        else:
            result = answer(message, self.retriever, self.llm, self.min_score,
                            history=history, search_query=query)
        memory = self._memory.pop(session_id, None) or deque(maxlen=self.max_turns_memory * 2)
        self._memory[session_id] = memory  # most recently used goes last
        while len(self._memory) > self.max_sessions:
            self._memory.popitem(last=False)
        memory.append({"role": "user", "content": message})
        memory.append({"role": "assistant", "content": result.text})
        return result
