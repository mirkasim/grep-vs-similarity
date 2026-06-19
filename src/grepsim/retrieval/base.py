"""Common retriever interface so backends are cleanly swappable."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class SearchHit:
    doc_id: str
    score: float


class Retriever:
    name: str = "base"

    def build(self, corpus_dir: Path, docs: dict[str, str]) -> "BuildStats":
        """Build whatever index the backend needs. Return build statistics."""
        raise NotImplementedError

    def search(self, query: str, k: int) -> list[SearchHit]:
        """Return up to k hits, best first."""
        raise NotImplementedError


@dataclass
class BuildStats:
    backend: str
    build_seconds: float
    index_bytes: int  # on-disk / in-memory footprint of the index
    embedding_calls: int  # number of texts embedded (0 for lexical)
