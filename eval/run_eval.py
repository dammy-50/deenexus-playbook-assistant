"""Run the evaluation set against a built index.

    python eval/run_eval.py --index index --out eval/report.json            # Gemini
    python eval/run_eval.py --index index --llm claude                      # Claude
    python eval/run_eval.py --index index --store pg --out eval/report-pg.json  # pgvector
    python eval/run_eval.py --fake                                          # offline smoke test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playbook_assistant import config
from playbook_assistant.embeddings import EmbeddingError, FakeEmbedder, GeminiEmbedder
from playbook_assistant.evaluate import missing_gold, run_eval
from playbook_assistant.llm import ClaudeLLM, FakeLLM, GeminiLLM, LLMError, gemini_judge
from playbook_assistant.retriever import Retriever
from playbook_assistant.vectorstore import NumpyVectorStore

HERE = Path(__file__).parent


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, default=Path("index"))
    p.add_argument("--questions", type=Path, default=HERE / "questions.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "report.json")
    p.add_argument("--llm", choices=["gemini", "claude"], default="gemini")
    p.add_argument("--min-score", type=float, default=config.MIN_SCORE)
    p.add_argument("--store", choices=["numpy", "pg"], default="numpy")
    p.add_argument("--check-gold", action="store_true",
                   help="only check every gold heading exists in the index, then exit")
    p.add_argument("--fresh", action="store_true",
                   help="ignore saved progress and start the evaluation again")
    p.add_argument("--fake", action="store_true", help="offline: fake embeddings, fake model")
    args = p.parse_args(argv)

    items = [json.loads(line) for line in args.questions.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    store = NumpyVectorStore.load(args.index)
    missing = missing_gold(items, [c.heading for c in store.chunks])
    if missing:
        print("Gold headings not found in the index:", *missing, sep="\n  ")
        return 1
    if args.check_gold:
        print(f"All gold headings in {len(items)} questions exist in the index.")
        return 0
    if args.store == "pg":
        from playbook_assistant.pgstore import PgVectorStore

        store = PgVectorStore(dim=store.dim)
    if args.fake:
        embedder, llm, judge = FakeEmbedder(dim=store.dim), FakeLLM("Offline answer [1]."), None
    else:
        embedder = GeminiEmbedder(dim=store.dim)
        llm = ClaudeLLM() if args.llm == "claude" else GeminiLLM()
        judge = llm if args.llm == "claude" else gemini_judge()
    checkpoint = args.out.with_name(args.out.stem + ".progress.jsonl")
    if args.fresh:
        checkpoint.unlink(missing_ok=True)
    try:
        report = run_eval(items, Retriever(store, embedder), llm, judge=judge,
                          min_score=args.min_score, checkpoint=checkpoint,
                          progress=lambda line: print(line, flush=True))
    except (LLMError, EmbeddingError) as exc:
        saved = len(checkpoint.read_text(encoding="utf-8").splitlines()) if checkpoint.exists() else 0
        print(f"\nStopped after {saved}/{len(items)} questions: {str(exc)[:200]}")
        print("Progress is saved. Run the same command again later (a free-tier daily quota "
              "resets at midnight Pacific time) and it continues where it stopped.")
        return 2
    report["models"] = {"answers": getattr(llm, "model", type(llm).__name__),
                        "judge": getattr(judge, "model", None)}
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    cols = ["n", "hit@1", "hit@5", "faithfulness", "refusal_accuracy", "p50_ms", "p95_ms"]
    print("tag".ljust(14) + "".join(c.rjust(18) for c in cols))
    for tag, row in [("overall", report["overall"]), *report["by_tag"].items()]:
        cells = [row.get(c, "-") for c in cols]
        print(tag.ljust(14) + "".join(
            (f"{v:.3f}" if isinstance(v, float) else str(v)).rjust(18) for v in cells))
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
