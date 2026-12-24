import importlib.util
import json
from pathlib import Path

from playbook_assistant.cli import main as cli_main

ROOT = Path(__file__).parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "mini_playbook.html"


def _run_eval_main():
    spec = importlib.util.spec_from_file_location("run_eval", ROOT / "eval" / "run_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main


def test_run_eval_cli_keeps_a_checkpoint_and_reuses_it(tmp_path, capsys):
    index = tmp_path / "index"
    cli_main(["build-index", "--out", str(index), "--fake", "--sources", str(FIXTURE)])
    questions = tmp_path / "q.jsonl"
    questions.write_text("\n".join(json.dumps(
        {"id": f"q{i}", "tag": "core", "question": "missing values?",
         "gold_headings": ["Missing values"]}) for i in range(3)), encoding="utf-8")
    run = _run_eval_main()
    args = ["--fake", "--index", str(index), "--questions", str(questions),
            "--out", str(tmp_path / "report.json")]
    assert run(args) == 0
    ckpt = tmp_path / "report.progress.jsonl"
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 3
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["models"] == {"answers": "FakeLLM", "judge": None}
    assert "[3/3] q2" in capsys.readouterr().out
    assert run(args) == 0  # second run reuses all three saved rows
    assert len(ckpt.read_text(encoding="utf-8").splitlines()) == 3
