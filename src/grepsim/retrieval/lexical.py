"""Lexical backends: ripgrep (pure substring) and BM25 (fairer lexical baseline).

Pure grep is substring-only and has no notion of ranking beyond match count, so
it stands in for "the index file is enough." BM25 is the honest lexical baseline
you'd reach for when the wiki grows and you want *proper* search before ever
touching embeddings.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .base import Retriever, SearchHit, BuildStats

_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9/._-]*")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class GrepRetriever(Retriever):
    """ripgrep over the docs folder. Ranking = number of query terms matched,
    tie-broken by total match count. Infra cost: zero, index build: nothing."""

    name = "grep"

    def __init__(self) -> None:
        self.corpus_dir: Path | None = None
        self.docs_dir: Path | None = None
        self._rg = shutil.which("rg")

    def build(self, corpus_dir: Path, docs: dict[str, str]) -> BuildStats:
        t0 = time.perf_counter()
        self.corpus_dir = corpus_dir
        self.docs_dir = corpus_dir / "docs"
        # No index to build — that's the whole point.
        return BuildStats(self.name, time.perf_counter() - t0, index_bytes=0, embedding_calls=0)

    def _terms(self, query: str) -> list[str]:
        # Treat the query as a set of OR-ed terms. For exact phrases (multi-word
        # with spaces) we also try the whole phrase as one term — grep handles
        # substring phrases natively, which is exactly its strength.
        terms = _TOKEN_RE.findall(query)
        if " " in query.strip():
            terms = [query.strip()] + terms
        return terms

    def _count(self, term: str) -> dict[str, int]:
        """doc_id -> match count for a single term (fixed-string, case-insensitive)."""
        assert self.docs_dir is not None
        counts: dict[str, int] = {}
        if self._rg:
            # -F fixed string, -i case-insensitive, -c count per file, -o not needed
            proc = subprocess.run(
                [self._rg, "-F", "-i", "-c", "--", term, str(self.docs_dir)],
                capture_output=True, text=True,
            )
            for line in proc.stdout.splitlines():
                if ":" not in line:
                    continue
                path, _, cnt = line.rpartition(":")
                doc_id = Path(path).stem
                try:
                    counts[doc_id] = int(cnt)
                except ValueError:
                    pass
        else:  # pragma: no cover - fallback when ripgrep is absent
            needle = term.lower()
            for p in self.docs_dir.glob("*.md"):
                c = p.read_text(encoding="utf-8").lower().count(needle)
                if c:
                    counts[p.stem] = c
        return counts

    def search(self, query: str, k: int) -> list[SearchHit]:
        terms = self._terms(query)
        # term_hits[doc] = (distinct_terms_matched, total_matches)
        distinct: dict[str, int] = {}
        total: dict[str, int] = {}
        for term in terms:
            for doc_id, c in self._count(term).items():
                distinct[doc_id] = distinct.get(doc_id, 0) + 1
                total[doc_id] = total.get(doc_id, 0) + c
        ranked = sorted(distinct, key=lambda d: (distinct[d], total[d]), reverse=True)
        return [SearchHit(d, float(distinct[d] + 0.001 * total[d])) for d in ranked[:k]]


class BM25Retriever(Retriever):
    """Okapi BM25 over tokenized whole documents (rank_bm25)."""

    name = "bm25"

    def __init__(self) -> None:
        self.doc_ids: list[str] = []
        self.bm25 = None

    def build(self, corpus_dir: Path, docs: dict[str, str]) -> BuildStats:
        from rank_bm25 import BM25Okapi

        t0 = time.perf_counter()
        self.doc_ids = list(docs.keys())
        tokenized = [_tokenize(docs[d]) for d in self.doc_ids]
        self.bm25 = BM25Okapi(tokenized)
        # rough in-memory footprint: total tokens * ~8 bytes bookkeeping
        approx_bytes = sum(len(t) for t in tokenized) * 8
        return BuildStats(self.name, time.perf_counter() - t0,
                          index_bytes=approx_bytes, embedding_calls=0)

    def search(self, query: str, k: int) -> list[SearchHit]:
        assert self.bm25 is not None
        scores = self.bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        hits = [SearchHit(self.doc_ids[i], float(scores[i])) for i in order[:k]
                if scores[i] > 0]
        return hits
