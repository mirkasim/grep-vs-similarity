"""Deterministic synthetic trading corpus.

Why synthetic? Ground truth is the expensive part of any retrieval benchmark.
By *generating* the corpus we know, by construction, exactly which documents are
relevant to each query — no hand-labeling, fully reproducible from a seed.

Each document is a short trading-journal / market-wrap note carrying:
  - an ISO date in 2026                       (exact-match fodder)
  - one or two instruments e.g. AAPL, EUR/USD (exact-match fodder)
  - sometimes an error/order-reject code      (exact-match fodder)
  - one or two *themes*                        (keyword + semantic ground truth)

Themes are the crux of the experiment. Each theme has two disjoint vocabularies:
  - `doc_sentences`  — the wording that appears IN the documents
  - the query for that theme (see queries.py) deliberately paraphrases it.
For the SEMANTIC buckets the query shares almost no surface tokens with the
relevant docs, so lexical backends must miss them while embeddings can recover
them. That is the honest core of the test.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from datetime import date, timedelta
from pathlib import Path

SEED = 20260617

# Each themed query should resolve to a small, retrievable relevant set so that
# recall@k is actually meaningful (not capped by an oversized denominator).
PLANT_PER_THEME = 6

# A distinctive exact phrase planted into a handful of docs, for the
# "lines containing this exact phrase" exact-match query.
SPECIAL_PHRASE = "liquidity air pocket at 14:32 GMT"
SPECIAL_PHRASE_DOCS = 4

# Wide instrument pool so any single ticker occurs in a modest number of docs
# (keeps exact-ticker relevant sets within reach of k).
INSTRUMENTS = [
    "AAPL", "MSFT", "NVDA", "TSLA", "AMZN", "META", "GOOGL", "JPM",
    "NFLX", "AMD", "INTC", "BA", "DIS", "KO", "XOM", "PFE",
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CHF", "USD/CAD", "XAU/USD",
    "BTC/USD", "ETH/USD", "WTI", "SPX", "NDX", "VIX", "DXY",
]

# Themes. `tag` is the ground-truth label. `doc_sentences` is the wording the
# documents use. The matching query (queries.py) paraphrases this wording.
THEMES: dict[str, dict] = {
    "cb_tightening_strengthens_ccy": {
        "tag": "cb-tightening",
        "doc_sentences": [
            "The monetary authority lifted its benchmark lending rate by 25 basis points, and the domestic unit firmed sharply against its peers.",
            "Policymakers struck a hawkish tone at the meeting; the home currency drew steady support as front-end yields climbed.",
            "After officials signalled tighter policy ahead, the local money appreciated and bond yields pushed higher.",
        ],
    },
    "cb_easing_weakens_ccy": {
        "tag": "cb-easing",
        "doc_sentences": [
            "Rate-setters trimmed the policy rate and flagged further accommodation, sending the domestic unit broadly lower.",
            "A dovish pivot from the central bank pressured the home currency as yields slid across the curve.",
            "With officials leaning toward looser settings, the local money depreciated against the basket.",
        ],
    },
    "earnings_beat_rally": {
        "tag": "earnings-beat",
        "doc_sentences": [
            "The company crushed top- and bottom-line estimates and guided above consensus; shares gapped up at the open.",
            "A blowout quarter with margins well ahead of forecasts sent the stock surging in after-hours trade.",
            "Results topped the Street handily and management raised the full-year outlook, lifting the name double digits.",
        ],
    },
    "earnings_miss_selloff": {
        "tag": "earnings-miss",
        "doc_sentences": [
            "The firm whiffed on revenue and slashed guidance; the stock cratered and dragged the sector with it.",
            "A soft print and a gloomy outlook gutted sentiment, and the name was hammered into the close.",
            "Disappointing numbers and a guidance cut triggered a steep slide in the shares.",
        ],
    },
    "risk_off_safe_haven": {
        "tag": "risk-off",
        "doc_sentences": [
            "Escalating geopolitical tension spooked markets; capital fled into gold, the franc, and the yen as equities buckled.",
            "A flight to quality gripped the tape, with haven assets bid and cyclical risk dumped wholesale.",
            "Fear gauges spiked and investors hid in defensive havens while stocks were sold indiscriminately.",
        ],
    },
    "liquidity_thin_volatile": {
        "tag": "thin-liquidity",
        "doc_sentences": [
            "Holiday-thinned order books amplified every tick; slippage was brutal and spreads gapped on light flow.",
            "With the desk half-staffed, depth evaporated and prices whipsawed on negligible size.",
            "Thin conditions exaggerated the moves, and fills came in well away from the screen.",
        ],
    },
    "oil_supply_shock": {
        "tag": "oil-supply",
        "doc_sentences": [
            "An unexpected output cut from major producers tightened the barrel and rocketed crude higher.",
            "Supply disruptions at a key terminal squeezed inventories and lit a fire under energy prices.",
            "Producers surprised the market by curbing pumping, and the crude complex screamed higher.",
        ],
    },
    "inflation_hot_print": {
        "tag": "hot-inflation",
        "doc_sentences": [
            "Consumer prices ran far hotter than expected, reviving bets on a longer tightening campaign.",
            "A scorching cost-of-living report blew past forecasts and repriced the rate path higher.",
            "Price pressures proved stickier than hoped, and the market braced for a harder policy line.",
        ],
    },
}

# Generic filler so docs aren't pure theme sentences (more realistic, and gives
# BM25 a fairer shot via shared vocabulary).
FILLER = [
    "Volume was about average for the session.",
    "The desk kept risk light into the number.",
    "Note to self: size down until the range resolves.",
    "Tape felt heavy through the European morning.",
    "Watching the prior-day high as the key pivot.",
    "Stops trailed below the session low.",
    "No fresh catalysts on the calendar tomorrow.",
    "Carry trades stayed broadly in favour.",
    "Breadth was unconvincing despite the index print.",
    "Will revisit the thesis after the close.",
]

ERROR_CODES = [f"E{n}" for n in (1001, 1234, 2048, 3110, 4096, 5005, 7331, 8088, 9001)]


@dataclass
class DocMeta:
    doc_id: str
    path: str
    date: str
    instruments: list[str]
    error_code: str | None
    themes: list[str]  # theme keys
    tags: list[str]    # theme tags (ground-truth labels)


def _make_body(rng: random.Random, theme: str | None, instruments: list[str],
               d: str, error_code: str | None, special: bool) -> str:
    """A signal doc (theme is set) expresses one theme in its own vocabulary; a
    noise doc (theme is None) is generic chatter only. Both share the exact-match
    fodder (instruments, date, optional error code)."""
    header = [f"# Market note — {d}", "", f"Instruments in focus: {' and '.join(instruments)}.", ""]
    body: list[str] = []
    if theme is not None:
        n = rng.randint(2, len(THEMES[theme]["doc_sentences"]))
        body.extend(rng.sample(THEMES[theme]["doc_sentences"], n))
    # filler chatter (theme-free, so it never leaks a theme into a noise doc)
    for _ in range(rng.randint(2, 4)):
        body.append(rng.choice(FILLER))
    if special:
        body.append(f"Desk flagged a {SPECIAL_PHRASE}; flows dried up and the print gapped.")
    if error_code:
        body.append(
            f"Execution log: order rejected with code {error_code} on the {rng.choice(instruments)} ticket; "
            "resubmitted after a manual check."
        )
    rng.shuffle(body)
    return "\n".join(header + body) + "\n"


def generate(out_dir: Path, n_docs: int = 150) -> list[DocMeta]:
    """Generate the corpus and a ground-truth manifest. Fully deterministic.

    Layout: a large *noise* layer (generic chatter) plus a small number of
    *signal* docs planted per theme. Small relevant sets keep recall@k
    meaningful and let the semantic contrast actually surface.
    """
    rng = random.Random(SEED)
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    theme_keys = list(THEMES.keys())
    start = date(2026, 1, 1)

    # Assign a theme (or None) to each doc slot: PLANT_PER_THEME signal docs per
    # theme, the rest noise. Shuffle so signal docs are scattered through the corpus.
    assignments: list[str | None] = []
    for t in theme_keys:
        assignments.extend([t] * PLANT_PER_THEME)
    assignments.extend([None] * (n_docs - len(assignments)))
    if len(assignments) > n_docs:
        raise ValueError(f"too many planted docs ({len(assignments)}) for n_docs={n_docs}")
    rng.shuffle(assignments)

    # Choose which doc slots carry the special exact phrase.
    special_slots = set(rng.sample(range(n_docs), SPECIAL_PHRASE_DOCS))

    metas: list[DocMeta] = []
    for i in range(n_docs):
        doc_id = f"doc_{i:04d}"
        d = (start + timedelta(days=rng.randint(0, 364))).isoformat()
        instruments = rng.sample(INSTRUMENTS, rng.randint(1, 2))
        theme = assignments[i]
        error_code = rng.choice(ERROR_CODES) if rng.random() < 0.30 else None
        body = _make_body(rng, theme, instruments, d, error_code, i in special_slots)
        path = docs_dir / f"{doc_id}.md"
        path.write_text(body, encoding="utf-8")
        metas.append(DocMeta(
            doc_id=doc_id,
            path=str(path.relative_to(out_dir)),
            date=d,
            instruments=instruments,
            error_code=error_code,
            themes=[theme] if theme else [],
            tags=[THEMES[theme]["tag"]] if theme else [],
        ))

    manifest = {
        "seed": SEED,
        "n_docs": n_docs,
        "instruments": INSTRUMENTS,
        "error_codes": ERROR_CODES,
        "special_phrase": SPECIAL_PHRASE,
        "themes": {k: v["tag"] for k, v in THEMES.items()},
        "docs": [asdict(m) for m in metas],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return metas


def load_manifest(out_dir: Path) -> dict:
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


def load_docs(out_dir: Path) -> dict[str, str]:
    """doc_id -> full text."""
    manifest = load_manifest(out_dir)
    docs = {}
    for m in manifest["docs"]:
        docs[m["doc_id"]] = (out_dir / m["path"]).read_text(encoding="utf-8")
    return docs
