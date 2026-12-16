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
from collections.abc import Callable
from pathlib import Path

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


def _load_checkpoint(path: Path | None) -> dict[str, dict]:
    if path is None or not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["id"]: r for r in rows}


def run_eval(items: list[dict], retriever, llm, judge=None,
             min_score: float = config.MIN_SCORE, checkpoint: Path | None = None,
             progress: Callable[[str], None] | None = None) -> dict:
    """Score every item. With a checkpoint file, each finished question is saved as it
    completes and skipped on the next run, so a quota stop loses nothing."""
    done = _load_checkpoint(checkpoint)
    rows = []
    for i, item in enumerate(items, 1):
        if item["id"] in done:
            rows.append(done[item["id"]])
            continue
        hits = retriever.search(item["question"])
        start = time.perf_counter()
        result = answer(item["question"], retriever, llm, min_score)
        latency = (time.perf_counter() - start) * 1000
        context = build_context([h for h in hits if h.score >= min_score])
        row = {
            "id": item["id"], "tag": item["tag"], "gold": item.get("gold_headings", []),
            "retrieved": [h.chunk.heading for h in hits],
            "answer": result.text, "refused": result.refused, "latency_ms": latency,
            "faithfulness": (judge_one(result.text, context, judge)
                             if judge is not None and not result.refused else None),
        }
        rows.append(row)
        if checkpoint is not None:
            with checkpoint.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if progress is not None:
            progress(f"[{i}/{len(items)}] {item['id']} {'refused' if row['refused'] else 'answered'}")
    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    return {
        "overall": _summary(rows, judge),
        "by_tag": {t: _summary(rs, judge) for t, rs in sorted(by_tag.items())},
        "items": rows,
    }
