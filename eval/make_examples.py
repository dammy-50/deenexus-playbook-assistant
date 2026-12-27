"""Write docs/examples.json, the saved answers on the demo page, from the graded test run.

    python eval/make_examples.py

Answers are copied word for word from eval/report.json, so the page never shows an
answer the assistant did not give.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PICKS = {
    "core-09": "An ordinary question",
    "core-19": "A longer, practical question",
    "informal-1": "A question in Nigerian Pidgin",
    "oos-2": "A question the books don't cover",
    "informal-2": "The weakest answer in my 50-question test",
}
# "Clean the data" is a heading in two books; the answer itself says [1] is Python, [2] Excel.
SAME_HEADING = {("informal-1", 1): "playbook_python.html", ("informal-1", 2): "playbook_excel.html"}


def main() -> None:
    def load(path):
        return json.loads((ROOT / path).read_text(encoding="utf-8"))

    lines = (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = {q["id"]: q["question"] for q in map(json.loads, lines)}
    graded = {i["id"]: i for i in load("eval/report.json")["items"]}
    books: dict[str, set] = {}
    for chunk in load("index/chunks.json")["chunks"]:
        books.setdefault(" > ".join(chunk["heading_path"]), set()).add(chunk["source"])

    out = []
    for key, label in PICKS.items():
        item, citations = graded[key], []
        cited = {int(n) for g in re.findall(r"\[([\d, ]+)\]", item["answer"]) for n in g.split(",")}
        for n in sorted(cited):
            heading = item["retrieved"][n - 1]
            source = SAME_HEADING.get((key, n)) or next(iter(books[heading]))
            if (key, n) not in SAME_HEADING and len(books[heading]) != 1:
                raise SystemExit(f"{key} [{n}]: '{heading}' is in several books; add it above")
            citations.append({"n": n, "source": source, "heading": heading})
        out.append({"label": label, "question": questions[key], "answer": item["answer"].strip(),
                    "refused": item["refused"], "citations": citations})
    text = json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    (ROOT / "docs/examples.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(out)} saved answers")


if __name__ == "__main__":
    main()
