"""Turn playbook files (HTML or PDF) into heading-aware sections."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from . import config
from .models import Chunk, Section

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


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _pieces(text: str, max_chars: int) -> list[str]:
    """Split text into paragraphs, then sentences, then hard slices, each <= max_chars."""
    out: list[str] = []
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if len(para) <= max_chars:
            out.append(para)
            continue
        for sent in _SENTENCE_END.split(para):
            while len(sent) > max_chars:
                out.append(sent[:max_chars])
                sent = sent[max_chars:]
            if sent:
                out.append(sent)
    return out


def chunk_sections(
    sections: list[Section],
    max_chars: int = config.CHUNK_MAX_CHARS,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[Chunk]:
    """Pack each section's pieces into bodies of <= max_chars; each new body starts with the
    last `overlap` characters of the previous one. Text = heading path + newline + body."""
    chunks: list[Chunk] = []
    for sec in sections:
        bodies: list[str] = []
        current = ""
        for piece in _pieces(sec.text, max_chars - overlap - 2):
            candidate = f"{current}\n\n{piece}" if current else piece
            if len(candidate) <= max_chars:
                current = candidate
                continue
            bodies.append(current)
            current = f"{current[-overlap:]}\n\n{piece}" if overlap else piece
        if current:
            bodies.append(current)

        prefix = " > ".join(sec.heading_path)
        for i, body in enumerate(bodies):
            key = f"{sec.source}|{'/'.join(sec.heading_path)}|{i}"
            cid = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
            chunks.append(Chunk(cid, sec.source, sec.heading_path, f"{prefix}\n{body}"))
    return chunks
