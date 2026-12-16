"""Evaluation: retrieval hit-rate, answer faithfulness, refusal accuracy and latency.

Each eval item: {"id", "question", "gold_headings": [...], "tag": "core|informal|out_of_scope"}.
A retrieval "hit" means a gold heading appears (case-insensitive substring) in the heading
path of one of the top-k retrieved chunks.
"""

from __future__ import annotations

import json
import re
import statistics
import time
from collections import defaultdict

from . import config
from .answer import answer, build_context

JUDGE_PROMPT = """You check whether an answer is supported by source passages.
Split the answer into its factual claims. Count how many are directly supported by the \
passages. Reply with JSON only: {"supported": <int>, "total": <int>}"""

_JSON = re.compile(r"\{.*\}", re.DOTALL)


def _hit(headings: list[str], gold: list[str]) -> bool:
    return any(g.lower() in h.lower() for h in headings for g in gold)


def missing_gold(items: list[dict], headings: list[str]) -> list[tuple[str, str]]:
    """Gold headings that match no heading in the index: (item id, heading) pairs."""
    low = [h.lower() for h in headings]
    return [(it["id"], g) for it in items for g in it.get("gold_headings", [])
            if not any(g.lower() in h for h in low)]


def hit_at_k(results: list[list[str]], gold: list[list[str]], k: int) -> float:
    scored = [_hit(r[:k], g) for r, g in zip(results, gold, strict=True) if g]
    return sum(scored) / len(scored) if scored else 0.0


def refusal_accuracy(tags: list[str], refused: list[bool]) -> float:
    right = [r == (t == "out_of_scope") for t, r in zip(tags, refused, strict=True)]
    return sum(right) / len(right) if right else 0.0


def judge_one(answer_text: str, context: str, judge_llm) -> float | None:
    reply = judge_llm.generate(
        JUDGE_PROMPT, [{"role": "user", "content": f"Passages:\n{context}\n\nAnswer:\n{answer_text}"}]
    )
    try:
        data = json.loads(_JSON.search(reply).group(0))
        total = int(data["total"])
        return min(int(data["supported"]), total) / total if total > 0 else None
    except (AttributeError, ValueError, KeyError, TypeError):
        return None


def _mean(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0


def faithfulness(answers: list[str], contexts: list[str], judge_llm) -> float:
    return _mean([judge_one(a, c, judge_llm) for a, c in zip(answers, contexts, strict=True)])


def _summary(rows: list[dict], judge) -> dict:
    lat = sorted(r["latency_ms"] for r in rows)
    answered = [r for r in rows if not r["refused"]]
    out = {
        "n": len(rows),
        "hit@1": hit_at_k([r["retrieved"] for r in rows], [r["gold"] for r in rows], 1),
        "hit@5": hit_at_k([r["retrieved"] for r in rows], [r["gold"] for r in rows], 5),
        "refusal_accuracy": refusal_accuracy([r["tag"] for r in rows], [r["refused"] for r in rows]),
        "p50_ms": round(statistics.median(lat), 1) if lat else 0.0,
        "p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else 0.0,
    }
    if judge is not None:
        out["faithfulness"] = _mean([r["faithfulness"] for r in answered])
    return out


def run_eval(items: list[dict], retriever, llm, judge=None,
             min_score: float = config.MIN_SCORE) -> dict:
    rows = []
    for item in items:
        hits = retriever.search(item["question"])
        start = time.perf_counter()
        result = answer(item["question"], retriever, llm, min_score)
        rows.append({
            "id": item["id"], "tag": item["tag"], "gold": item.get("gold_headings", []),
            "retrieved": [h.chunk.heading for h in hits],
            "answer": result.text, "refused": result.refused,
            "context": build_context([h for h in hits if h.score >= min_score]),
            "latency_ms": (time.perf_counter() - start) * 1000,
        })
        row = rows[-1]
        row["faithfulness"] = (judge_one(row["answer"], row["context"], judge)
                               if judge is not None and not row["refused"] else None)
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    return {
        "overall": _summary(rows, judge),
        "by_tag": {t: _summary(rs, judge) for t, rs in sorted(by_tag.items())},
        "items": [{k: v for k, v in r.items() if k != "context"} for r in rows],
    }
