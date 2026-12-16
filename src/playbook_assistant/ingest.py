"""Turn playbook files (HTML or PDF) into heading-aware sections."""

from __future__ import annotations

from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from . import config
from .models import Section

HEADINGS = ("h1", "h2", "h3")
NOISE = ("style", "script", "nav", "footer", "noscript", "svg")
BLOCKS = {"p", "li", "td", "th", "div", "section", "article", "blockquote", "pre", "dd", "dt",
          "figcaption", "caption", "tr"}


def _clean(text: str) -> str:
    return " ".join(text.split())


def _block_of(node: NavigableString) -> Tag | None:
    for parent in node.parents:
        if parent.name in BLOCKS:
            return parent
    return None


def load_html(path: Path) -> list[Section]:
    path = Path(path)
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    for tag in soup.find_all(NOISE):
        tag.decompose()
    root = soup.body or soup
    title = path.stem

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    paras: list[list[str]] = []
    last_block: Tag | None = None

    def flush() -> None:
        if not stack:
            return
        text = "\n\n".join(" ".join(p) for p in paras if p).strip()
        if len(text) >= config.MIN_SECTION_CHARS:
            sections.append(Section(path.name, title, tuple(h for _, h in stack), text))

    for node in root.descendants:
        if isinstance(node, Tag) and node.name in HEADINGS:
            flush()
            paras, last_block = [], None
            level = int(node.name[1])
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, _clean(node.get_text(" "))))
        elif isinstance(node, NavigableString) and not isinstance(node, Comment):
            if any(p.name in HEADINGS for p in node.parents):
                continue
            text = _clean(str(node))
            if not text or type(node) is not NavigableString:
                continue
            block = _block_of(node)
            if block is not last_block or not paras:
                paras.append([])
                last_block = block
            paras[-1].append(text)
    flush()
    return sections


def load_pdf(path: Path) -> list[Section]:
    from pypdf import PdfReader

    path = Path(path)
    out = []
    for n, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if len(text) >= config.MIN_SECTION_CHARS:
            out.append(Section(path.name, path.stem, (path.stem, f"Page {n}"), text))
    return out


def load_sources(paths: list[Path]) -> list[Section]:
    sections: list[Section] = []
    for p in map(Path, paths):
        if p.suffix.lower() == ".pdf":
            sections += load_pdf(p)
        elif p.suffix.lower() in (".html", ".htm"):
            sections += load_html(p)
        else:
            raise ValueError(f"Unsupported source type: {p.name}")
    return sections
