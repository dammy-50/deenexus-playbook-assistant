"""Write docs/examples.json, the saved answers on the demo page, from the graded test run.

    python eval/make_examples.py

Answers and scores are copied from eval/report.json, so the page never shows an answer
the assistant did not give.
"""

import json
import re
from pathlib import Path

from playbook_assistant.evaluate import hit_at_k

ROOT = Path(__file__).resolve().parent.parent
GROUPS = [
    ("Machine learning", ["core-09", "core-04", "core-05", "core-21", "core-19", "core-29"]),
    ("Working with data", ["core-32", "core-36", "core-37", "core-38"]),
    ("Asked in Nigerian Pidgin", ["informal-1", "informal-3"]),
    ("Not in the books", ["oos-2", "oos-4"]),
    ("Where it struggled", ["informal-2", "informal-5"]),
]
NOTES = {
    "informal-2": "This is its weakest answer. The question asks for the book’s three rules, "
                  "but it found the wrong pages and wrote about the nine stops instead.",
    "informal-5": "The book backs this answer up, but it came from a different section from "
                  "the two I expected, so I count it as a miss.",
}
MEANINGS = {
    "informal-1": "Please, how do I clean my data before I start?",
    "informal-2": "What are the rules I must not break in machine learning?",
    "informal-3": "My boss wants me to present the analysis. How do I do it well?",
    "informal-5": "Please, how do I know if my model is overfitting or the test score is misleading?",
}
# "Clean the data" is in two books; the answer itself shows that [1] is Python and [2] is Excel.
SAME_HEADING = {("informal-1", 1): "playbook_python.html", ("informal-1", 2): "playbook_excel.html"}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def sources(key: str, item: dict, books: dict[str, set]) -> list[dict]:
    """One row per section, with every number in the answer that points to it."""
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", item["answer"])
    rows: dict[tuple, dict] = {}
    for n in sorted({int(n) for group in groups for n in group.split(",")}):
        heading = item["retrieved"][n - 1]
        # The report keeps headings only, so a section found in two books lists both.
        found_in = [SAME_HEADING[key, n]] if (key, n) in SAME_HEADING else sorted(books[heading])
        row = rows.setdefault((heading, *found_in),
                              {"numbers": [], "books": found_in, "heading": heading})
        row["numbers"].append(n)
    return list(rows.values())


def main() -> None:
    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = {q["id"]: q["question"] for q in map(json.loads, lines)}
    graded = {i["id"]: i for i in load("eval/report.json")["items"]}
    books: dict[str, set] = {}
    for chunk in load("index/chunks.json")["chunks"]:
        books.setdefault(" > ".join(chunk["heading_path"]), set()).add(chunk["source"])

    out = []
    for title, keys in GROUPS:
        items = []
        for key in keys:
            item = graded[key]
            found = None
            if item["gold"]:  # the same rule the test uses for hit@5
                found = hit_at_k([item["retrieved"]], [item["gold"]], 5) == 1
            items.append({
                "id": key, "question": questions[key], "note": NOTES.get(key, ""),
                "meaning": MEANINGS.get(key, ""),
                "answer": item["answer"].strip(), "refused": item["refused"],
                "found": found, "backed": item["faithfulness"],
                "citations": sources(key, item, books),
            })
        out.append({"title": title, "items": items})
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "docs/examples.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {sum(len(g['items']) for g in out)} saved answers")


if __name__ == "__main__":
    main()
