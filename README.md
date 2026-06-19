# grep vs. similarity

An empirical test of a scoped, falsifiable claim (after Karpathy's note on
`index.md` files):

> Plain text + grep/BM25 is **good enough** at small-to-medium scale and for
> query workloads dominated by exact / keyword lookups. You only *need*
> embedding-based vector search once queries become genuinely
> semantic / paraphrased.

This is **not** "grep beats vectors" — that's a strawman. The app locates
*where the line falls* by running the same query workload through three
backends and scoring each by bucket.

## Design

Three independent layers:

- **Corpus** — `src/grepsim/corpus.py` deterministically generates ~150
  synthetic trading notes (tickers, dates, error codes, themed prose).
  Ground truth is known *by construction*, so no hand-labeling.
- **Retrieval** — three swappable backends behind one interface:
  - `grep` — ripgrep substring search ("the index file is enough")
  - `bm25` — Okapi BM25, the fair lexical baseline
  - `vector` — local `all-MiniLM-L6-v2` embeddings + FAISS cosine
- **Evaluation** — `evaluate.py` scores precision@k / recall@k, cold & warm
  latency; `report.py` adds infrastructure footprint and a
  *cost-per-correct-answer* composite, then writes charts + a markdown report.

## Query buckets

| bucket | example | expectation |
| --- | --- | --- |
| `exact` | `AAPL`, `E1234`, `2026-03-15` | grep wins decisively |
| `keyword` | "earnings beat raised guidance shares surged" | BM25 ≈ vector |
| `semantic` | "a business reported underwhelming financials and its equity collapsed" | vector wins |

The semantic queries deliberately share almost no surface vocabulary with the
relevant docs, so lexical backends *must* miss them — the honest core of the test.

## Usage

```bash
uv sync                      # install deps (downloads a ~90MB embedding model on first vector run)
uv run grepsim all           # generate corpus + run workload + write report
uv run grepsim gen           # just generate the corpus
uv run grepsim run           # run workload (rebuilds indexes) -> results/
uv run grepsim demo AAPL     # ad-hoc: top hits for one query, all backends
uv run grepsim run --no-vector   # lexical-only (no torch / model download)
```

Outputs land in `results/`: `results.csv` (per-query), `report.md`, and PNG charts.

## Reading the result honestly

Lexical backends should own `exact` and stay competitive on `keyword`; `vector`
should pull clearly ahead on `semantic`. The takeaway is operational: **default
to lexical search; reach for a vector DB only when your query workload
demonstrably needs semantic matching.**
