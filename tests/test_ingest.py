from pathlib import Path

from playbook_assistant.ingest import load_html

FIXTURE = Path(__file__).parent / "fixtures" / "mini_playbook.html"


def test_load_html_splits_on_headings():
    secs = load_html(FIXTURE)
    assert [s.heading_path for s in secs] == [
        ("Guide", "Clean the data"),
        ("Guide", "Clean the data", "Missing values"),
        ("Guide", "Explore the data"),
    ]


def test_load_html_strips_style_script_nav():
    for s in load_html(FIXTURE):
        assert "color:" not in s.text
        assert "function(" not in s.text
        assert "Contact" not in s.text


def test_sections_carry_source_filename():
    assert {s.source for s in load_html(FIXTURE)} == {"mini_playbook.html"}


def test_section_text_excludes_child_heading_content():
    clean = load_html(FIXTURE)[0]
    assert "check every column" in clean.text
    assert "median imputation" not in clean.text


def test_heading_inside_header_tag_is_kept(tmp_path):
    page = tmp_path / "wf.html"
    page.write_text(
        "<body><header><h1>The Workflow</h1></header>"
        "<div><p>Step one: understand the task and who will use the answer you produce.</p></div></body>",
        encoding="utf-8",
    )
    secs = load_html(page)
    assert [s.heading_path for s in secs] == [("The Workflow",)]
