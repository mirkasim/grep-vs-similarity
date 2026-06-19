"""Run the query workload against each backend and score it.

Metrics per (query, backend):
  precision@k, recall@k for k in K_VALUES
  latency_cold_ms  — first (cache-cold) search
  latency_warm_ms  — median of repeated searches

Build-time metrics per backend: build_seconds, index_bytes, embedding_calls.
"""

from __future__ import annotations

import csv
import statistics
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from .retrieval import Retriever, SearchHit
from .queries import Query

K_VALUES = (1, 3, 5, 10)
WARM_REPEATS = 5


def precision_at_k(hits: list[SearchHit], expected: set[str], k: int) -> float:
    top = [h.doc_id for h in hits[:k]]
    if not top:
        return 0.0
    return sum(1 for d in top if d in expected) / len(top)


def recall_at_k(hits: list[SearchHit], expected: set[str], k: int) -> float:
    if not expected:
        return 0.0
    top = {h.doc_id for h in hits[:k]}
    return len(top & expected) / len(expected)


@dataclass
class QueryResult:
    qid: str
    bucket: str
    backend: str
    n_expected: int
    latency_cold_ms: float
    latency_warm_ms: float
    metrics: dict  # f"p@{k}" / f"r@{k}" -> value


def evaluate_backend(backend: Retriever, queries: list[Query]) -> list[QueryResult]:
    maxk = max(K_VALUES)
    results: list[QueryResult] = []
    for q in queries:
        expected = set(q.expected)

        t0 = time.perf_counter()
        hits = backend.search(q.text, maxk)
        cold_ms = (time.perf_counter() - t0) * 1000

        warm_samples = []
        for _ in range(WARM_REPEATS):
            t1 = time.perf_counter()
            backend.search(q.text, maxk)
            warm_samples.append((time.perf_counter() - t1) * 1000)
        warm_ms = statistics.median(warm_samples)

        metrics = {}
        for k in K_VALUES:
            metrics[f"p@{k}"] = precision_at_k(hits, expected, k)
            metrics[f"r@{k}"] = recall_at_k(hits, expected, k)

        results.append(QueryResult(q.qid, q.bucket, backend.name,
                                    len(expected), cold_ms, warm_ms, metrics))
    return results


def write_results_csv(path: Path, results: list[QueryResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = [f"{p}@{k}" for k in K_VALUES for p in ("p", "r")]
    fields = ["qid", "bucket", "backend", "n_expected",
              "latency_cold_ms", "latency_warm_ms"] + metric_keys
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {
                "qid": r.qid, "bucket": r.bucket, "backend": r.backend,
                "n_expected": r.n_expected,
                "latency_cold_ms": round(r.latency_cold_ms, 4),
                "latency_warm_ms": round(r.latency_warm_ms, 4),
            }
            for mk in metric_keys:
                row[mk] = round(r.metrics[mk], 4)
            w.writerow(row)
