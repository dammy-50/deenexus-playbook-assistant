"""Command line: build the index, or ask a question against it."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config
from .embeddings import FakeEmbedder, GeminiEmbedder
from .ingest import chunk_sections, load_sources
from .vectorstore import NumpyVectorStore


def build_index(out: Path, sources: list[Path], fake: bool, pg: bool = False) -> NumpyVectorStore:
    """Embed once, always save the NumPy index; with pg=True also load the same vectors
    into pgvector so the two stores can be compared on identical embeddings."""
    chunks = chunk_sections(load_sources(sources))
    embedder = FakeEmbedder() if fake else GeminiEmbedder()
    vectors = embedder.embed([c.text for c in chunks], task="document")
    store = NumpyVectorStore(dim=embedder.dim)
    store.add(chunks, vectors)
    store.save(out)
    if pg:
        from .pgstore import PgVectorStore

        pg_store = PgVectorStore(dim=embedder.dim)
        pg_store.create_schema()
        pg_store.add(chunks, vectors)
    return store


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="playbook-assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-index", help="chunk and embed the playbooks")
    b.add_argument("--out", type=Path, default=Path("index"))
    b.add_argument("--sources", type=Path, nargs="+", default=config.DEFAULT_SOURCES)
    b.add_argument("--fake", action="store_true", help="offline hashed embeddings (tests/CI)")
    b.add_argument("--pg", action="store_true", help="also load vectors into pgvector (DATABASE_URL)")
    args = parser.parse_args(argv)

    if args.command == "build-index":
        missing = [p for p in args.sources if not Path(p).exists()]
        if missing:
            print("Missing source files:\n  " + "\n  ".join(map(str, missing)), file=sys.stderr)
            return 1
        store = build_index(args.out, args.sources, args.fake, args.pg)
        print(f"Indexed {len(store)} chunks from {len(args.sources)} files into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
