"""Aggregate results into a CSV summary, charts, and a markdown report.

The headline number for a trading-tool pitch isn't raw accuracy — it's
"cost per correct answer": how much time/infrastructure each relevant document
retrieved actually costs you. We report it alongside the per-bucket accuracy so
the where-the-line-falls story is explicit.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .evaluate import QueryResult, K_VALUES
from .retrieval.base import BuildStats

BUCKET_ORDER = ["exact", "keyword", "semantic"]
HEADLINE_K = 10


@dataclass
class Cell:
    p_at_k: float
    r_at_k: float
    cold_ms: float
    warm_ms: float
    n_queries: int


def _aggregate(results: list[QueryResult]) -> dict[tuple[str, str], Cell]:
    groups: dict[tuple[str, str], list[QueryResult]] = defaultdict(list)
    for r in results:
        groups[(r.bucket, r.backend)].append(r)
    out = {}
    for (bucket, backend), rs in groups.items():
        out[(bucket, backend)] = Cell(
            p_at_k=statistics.mean(r.metrics[f"p@{HEADLINE_K}"] for r in rs),
            r_at_k=statistics.mean(r.metrics[f"r@{HEADLINE_K}"] for r in rs),
            cold_ms=statistics.mean(r.latency_cold_ms for r in rs),
            warm_ms=statistics.mean(r.latency_warm_ms for r in rs),
            n_queries=len(rs),
        )
    return out


def _backends(results: list[QueryResult]) -> list[str]:
    seen = []
    for r in results:
        if r.backend not in seen:
            seen.append(r.backend)
    return seen


def _cost_per_correct(results: list[QueryResult], build: dict[str, BuildStats]) -> dict[str, dict]:
    """Per backend: total wall time (build + all warm queries) divided by the
    number of relevant docs retrieved in top-k across the workload."""
    out = {}
    by_backend: dict[str, list[QueryResult]] = defaultdict(list)
    for r in results:
        by_backend[r.backend].append(r)
    for backend, rs in by_backend.items():
        correct = sum(r.metrics[f"r@{HEADLINE_K}"] * r.n_expected for r in rs)
        query_ms = sum(r.latency_warm_ms for r in rs)
        bs = build.get(backend)
        build_ms = (bs.build_seconds * 1000) if bs else 0.0
        total_ms = build_ms + query_ms
        out[backend] = {
            "correct_retrieved": round(correct, 1),
            "build_ms": round(build_ms, 1),
            "query_ms_total": round(query_ms, 1),
            "total_ms": round(total_ms, 1),
            "index_bytes": bs.index_bytes if bs else 0,
            "embedding_calls": bs.embedding_calls if bs else 0,
            "ms_per_correct": round(total_ms / correct, 2) if correct else float("inf"),
        }
    return out


# ---------------------------------------------------------------------------- charts
def _charts(results: list[QueryResult], out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    agg = _aggregate(results)
    backends = _backends(results)
    buckets = [b for b in BUCKET_ORDER if any((b, be) in agg for be in backends)]
    written = []

    def grouped_bar(metric_attr: str, title: str, ylabel: str, fname: str, ylim=None):
        x = np.arange(len(buckets))
        width = 0.8 / max(1, len(backends))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, be in enumerate(backends):
            vals = [getattr(agg[(b, be)], metric_attr) if (b, be) in agg else 0 for b in buckets]
            ax.bar(x + i * width, vals, width, label=be)
        ax.set_xticks(x + width * (len(backends) - 1) / 2)
        ax.set_xticklabels(buckets)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend()
        fig.tight_layout()
        p = out_dir / fname
        fig.savefig(p, dpi=120)
        plt.close(fig)
        written.append(p)

    grouped_bar("p_at_k", f"Precision@{HEADLINE_K} by query bucket",
                f"precision@{HEADLINE_K}", "precision_by_bucket.png", ylim=(0, 1.05))
    grouped_bar("r_at_k", f"Recall@{HEADLINE_K} by query bucket",
                f"recall@{HEADLINE_K}", "recall_by_bucket.png", ylim=(0, 1.05))

    # latency: mean warm latency per backend (log scale — they differ by orders)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    means = []
    for be in backends:
        rs = [r.latency_warm_ms for r in results if r.backend == be]
        means.append(statistics.mean(rs) if rs else 0)
    ax.bar(backends, means, color=["#4c78a8", "#f58518", "#54a24b"][:len(backends)])
    ax.set_ylabel("mean warm latency (ms, log)")
    ax.set_yscale("log")
    ax.set_title("Mean warm query latency by backend")
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    p = out_dir / "latency_by_backend.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    written.append(p)
    return written


# ---------------------------------------------------------------------------- markdown
def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def generate(results: list[QueryResult], build: dict[str, BuildStats],
             out_dir: Path, n_docs: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = _aggregate(results)
    backends = _backends(results)
    buckets = [b for b in BUCKET_ORDER if any((b, be) in agg for be in backends)]
    cpc = _cost_per_correct(results, build)
    charts = _charts(results, out_dir)

    lines: list[str] = []
    lines.append("# grep vs. similarity — empirical report\n")
    lines.append(
        f"Corpus: **{n_docs}** synthetic trading documents. "
        f"Headline metrics reported at k={HEADLINE_K}. "
        "Ground truth is by-construction (see `corpus.py` / `queries.py`).\n"
    )
    lines.append("## Thesis\n")
    lines.append(
        "> Plain text + grep/BM25 is good enough at small-to-medium scale and for "
        "exact/keyword query workloads; you only *need* embedding-based vector search "
        "once queries become genuinely semantic/paraphrased. This report locates that line.\n"
    )

    # accuracy table
    lines.append(f"## Accuracy by bucket (precision@{HEADLINE_K} / recall@{HEADLINE_K})\n")
    headers = ["bucket", "n queries"] + [f"{be} P / R" for be in backends]
    rows = []
    for b in buckets:
        nq = next((agg[(b, be)].n_queries for be in backends if (b, be) in agg), 0)
        row = [b, nq]
        for be in backends:
            c = agg.get((b, be))
            row.append(f"{c.p_at_k:.2f} / {c.r_at_k:.2f}" if c else "—")
        rows.append(row)
    lines.append(_md_table(headers, rows) + "\n")

    # latency table
    lines.append("## Latency (mean per query)\n")
    lrows = []
    for be in backends:
        rs = [r for r in results if r.backend == be]
        cold = statistics.mean(r.latency_cold_ms for r in rs)
        warm = statistics.mean(r.latency_warm_ms for r in rs)
        lrows.append([be, f"{cold:.2f}", f"{warm:.3f}"])
    lines.append(_md_table(["backend", "cold ms", "warm ms"], lrows) + "\n")

    # cost table
    lines.append("## Infrastructure & cost-per-correct-answer\n")
    crows = []
    for be in backends:
        c = cpc[be]
        idx_kb = c["index_bytes"] / 1024
        crows.append([be, c["embedding_calls"], f"{idx_kb:.1f}",
                      c["build_ms"], c["correct_retrieved"], c["ms_per_correct"]])
    lines.append(_md_table(
        ["backend", "embeddings", "index KB", "build ms", "correct retrieved", "ms / correct"],
        crows) + "\n")
    lines.append(
        "> *correct retrieved* = relevant docs surfaced in top-k summed over the workload. "
        "*ms / correct* folds index-build + query time into one number.\n"
    )

    # charts
    lines.append("## Charts\n")
    for p in charts:
        lines.append(f"![{p.stem}]({p.name})")
    lines.append("")

    # auto verdict
    lines.append("## Where the line falls\n")
    lines.append(_verdict(agg, backends, buckets) + "\n")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _best(agg, bucket, backends, attr):
    cells = [(be, getattr(agg[(bucket, be)], attr)) for be in backends if (bucket, be) in agg]
    return max(cells, key=lambda x: x[1]) if cells else (None, 0)


def _verdict(agg, backends, buckets) -> str:
    out = []
    for b in buckets:
        be, val = _best(agg, b, backends, "r_at_k")
        out.append(f"- **{b}**: best recall@{HEADLINE_K} = `{be}` ({val:.2f}).")
    out.append("")
    out.append(
        "Read together: lexical backends should own *exact* and stay competitive on "
        "*keyword*, while *vector* should pull clearly ahead on *semantic*. The practical "
        "takeaway mirrors Karpathy's point — **use lexical search by default; reach for "
        "vectors only when your query workload demonstrably needs semantic matching.**"
    )
    return "\n".join(out)
