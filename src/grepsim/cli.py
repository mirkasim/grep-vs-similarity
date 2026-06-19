"""Command-line entry point.

  grepsim gen      — generate the synthetic corpus + ground-truth manifest
  grepsim index    — build the vector index (lexical needs none)
  grepsim run      — run the query workload against all backends -> results.csv
  grepsim report   — aggregate -> summary.csv, charts, report.md
  grepsim all      — gen + run + report in one shot
  grepsim demo Q   — ad-hoc: show top hits for a single query, all backends
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import corpus
from .queries import build_queries
from .retrieval import GrepRetriever, BM25Retriever, VectorRetriever
from .evaluate import evaluate_backend, write_results_csv
from . import report as report_mod

DEFAULT_DATA = Path("data")
DEFAULT_RESULTS = Path("results")


def _build_all(data_dir: Path, with_vector: bool = True):
    docs = corpus.load_docs(data_dir)
    backends = [GrepRetriever(), BM25Retriever()]
    if with_vector:
        backends.append(VectorRetriever())
    build_stats = {}
    for b in backends:
        print(f"  building backend: {b.name} ...", flush=True)
        bs = b.build(data_dir, docs)
        build_stats[b.name] = bs
        print(f"    build={bs.build_seconds:.3f}s  index={bs.index_bytes/1024:.1f}KB  "
              f"embeddings={bs.embedding_calls}", flush=True)
    return docs, backends, build_stats


def cmd_gen(args):
    data_dir = Path(args.data)
    metas = corpus.generate(data_dir, n_docs=args.n_docs)
    print(f"generated {len(metas)} docs in {data_dir/'docs'}")
    print(f"manifest -> {data_dir/'manifest.json'}")


def cmd_index(args):
    data_dir = Path(args.data)
    _build_all(data_dir, with_vector=not args.no_vector)
    print("indexes built (in-memory; rebuilt per run).")


def cmd_run(args):
    data_dir = Path(args.data)
    results_dir = Path(args.results)
    if not (data_dir / "manifest.json").exists():
        sys.exit("no corpus found — run `grepsim gen` first.")
    manifest = corpus.load_manifest(data_dir)
    docs = corpus.load_docs(data_dir)
    queries = build_queries(manifest, docs)
    print(f"loaded {len(queries)} queries across buckets: "
          f"{sorted({q.bucket for q in queries})}")

    _, backends, build_stats = _build_all(data_dir, with_vector=not args.no_vector)

    all_results = []
    for b in backends:
        print(f"  evaluating: {b.name} ...", flush=True)
        all_results.extend(evaluate_backend(b, queries))

    raw_csv = results_dir / "results.csv"
    write_results_csv(raw_csv, all_results)
    print(f"raw results -> {raw_csv}")

    rpt = report_mod.generate(all_results, build_stats, results_dir, manifest["n_docs"])
    print(f"report -> {rpt}")


def cmd_report(args):
    # report is generated inside run(); this re-runs run() for convenience.
    cmd_run(args)


def cmd_all(args):
    cmd_gen(args)
    cmd_run(args)


def cmd_demo(args):
    data_dir = Path(args.data)
    docs = corpus.load_docs(data_dir)
    backends = [GrepRetriever(), BM25Retriever()]
    if not args.no_vector:
        backends.append(VectorRetriever())
    for b in backends:
        b.build(data_dir, docs)
    query = " ".join(args.query)
    print(f"\nquery: {query!r}\n")
    for b in backends:
        hits = b.search(query, args.k)
        print(f"[{b.name}]")
        for h in hits:
            print(f"  {h.doc_id}  score={h.score:.4f}")
        print()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="grepsim", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA), help="corpus directory")
    p.add_argument("--results", default=str(DEFAULT_RESULTS), help="results directory")
    p.add_argument("--no-vector", action="store_true",
                   help="skip the vector backend (no model download / torch needed)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen", help="generate corpus")
    g.add_argument("--n-docs", type=int, default=150)
    g.set_defaults(func=cmd_gen)

    sub.add_parser("index", help="build indexes").set_defaults(func=cmd_index)
    sub.add_parser("run", help="run workload + write report").set_defaults(func=cmd_run)
    sub.add_parser("report", help="alias for run").set_defaults(func=cmd_report)

    a = sub.add_parser("all", help="gen + run + report")
    a.add_argument("--n-docs", type=int, default=150)
    a.set_defaults(func=cmd_all)

    d = sub.add_parser("demo", help="show hits for one query")
    d.add_argument("query", nargs="+")
    d.add_argument("-k", type=int, default=5)
    d.set_defaults(func=cmd_demo)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
