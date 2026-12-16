from pathlib import Path

from playbook_assistant.cli import main
from playbook_assistant.vectorstore import NumpyVectorStore

FIXTURE = Path(__file__).parent / "fixtures" / "mini_playbook.html"


def test_build_index_fake_writes_files(tmp_path):
    out = tmp_path / "index"
    assert main(["build-index", "--out", str(out), "--fake", "--sources", str(FIXTURE)]) == 0
    assert (out / "vectors.npz").exists()
    assert (out / "chunks.json").exists()
    assert len(NumpyVectorStore.load(out)) == 3
