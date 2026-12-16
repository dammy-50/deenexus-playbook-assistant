"""Plain data types shared across the package."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Section:
    source: str
    title: str
    heading_path: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading_path: tuple[str, ...]
    text: str

    @property
    def heading(self) -> str:
        return " > ".join(self.heading_path)


@dataclass
class Hit:
    chunk: Chunk
    score: float
