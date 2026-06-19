"""The query workload, in three buckets, with ground truth resolved by
construction from the corpus manifest.

  exact    — ticker / error-code / date / exact-phrase lookups.
             Relevant = every doc literally containing the token. Grep should
             win decisively: perfect precision/recall, near-zero latency.

  keyword  — multi-term topical queries whose words overlap the documents'
             wording. Relevant = docs carrying that theme tag. BM25 should be
             competitive with vectors here.

  semantic — paraphrases that share almost no surface vocabulary with the
             relevant docs (and sometimes share words with IRRELEVANT docs, to
             probe lexical *precision*). Relevant = docs carrying that theme
             tag. Vector search should pull ahead here.

Ground truth is derived, not hand-typed:
  * exact   -> substring scan over the actual document text
  * keyword/semantic -> theme tag membership from the manifest
"""

from __future__ import annotations

import random
from dataclasses import dataclass

SEED = 4242


@dataclass
class Query:
    qid: str
    bucket: str  # exact | keyword | semantic
    text: str
    expected: list[str]  # ground-truth doc_ids


# Keyword queries: words that genuinely appear in the themed docs.
_KEYWORD_QUERIES = {
    "cb-tightening": "central bank hawkish benchmark rate hike currency firmed yields climbed",
    "earnings-beat": "earnings beat estimates raised guidance shares surged blowout quarter",
    "risk-off": "geopolitical tension flight to quality haven gold yen equities sold",
    "oil-supply": "producers output cut supply disruption crude energy prices higher",
    "hot-inflation": "consumer prices hotter than expected inflation report tightening bets",
}

# Semantic queries: paraphrased, deliberately low surface overlap with the docs.
_SEMANTIC_QUERIES = {
    "cb-tightening": "why did a nation's money get stronger after officials made borrowing more expensive",
    "cb-easing": "notes where loosening financial conditions dragged a country's exchange value down",
    "earnings-miss": "a business reported underwhelming financials and its equity value collapsed",
    "risk-off": "investors got scared and rotated capital into protective assets while stocks fell",
    "oil-supply": "crude jumped because the people who pump it decided to produce less of it",
    "liquidity-tag": "prices lurched around violently because hardly anyone was trading that day",
}
# note: the liquidity theme tag is "thin-liquidity"; mapped below.
_SEMANTIC_TAG_FIX = {"liquidity-tag": "thin-liquidity"}


def _docs_containing(docs: dict[str, str], token: str) -> list[str]:
    t = token.lower()
    return sorted(d for d, text in docs.items() if t in text.lower())


def _docs_with_tag(manifest: dict, tag: str) -> list[str]:
    return sorted(m["doc_id"] for m in manifest["docs"] if tag in m["tags"])


def build_queries(manifest: dict, docs: dict[str, str]) -> list[Query]:
    rng = random.Random(SEED)
    queries: list[Query] = []

    # ---- exact-match bucket -------------------------------------------------
    # tickers (pick instruments that actually occur)
    present_inst = [i for i in manifest["instruments"] if _docs_containing(docs, i)]
    for inst in rng.sample(present_inst, min(4, len(present_inst))):
        queries.append(Query(f"exact_ticker_{inst.replace('/', '')}", "exact",
                              inst, _docs_containing(docs, inst)))

    # error codes
    present_codes = [c for c in manifest["error_codes"] if _docs_containing(docs, c)]
    for code in rng.sample(present_codes, min(3, len(present_codes))):
        queries.append(Query(f"exact_code_{code}", "exact",
                              code, _docs_containing(docs, code)))

    # specific dates (pick dates that occur)
    dates_present = sorted({m["date"] for m in manifest["docs"]})
    for d in rng.sample(dates_present, min(3, len(dates_present))):
        queries.append(Query(f"exact_date_{d}", "exact",
                              d, _docs_containing(docs, d)))

    # exact phrase (a distinctive phrase planted into a few docs)
    phrase = manifest.get("special_phrase")
    if phrase:
        hits = _docs_containing(docs, phrase)
        if hits:
            queries.append(Query("exact_phrase_special", "exact", phrase, hits))

    # ---- keyword bucket -----------------------------------------------------
    for tag, text in _KEYWORD_QUERIES.items():
        expected = _docs_with_tag(manifest, tag)
        if expected:
            queries.append(Query(f"kw_{tag}", "keyword", text, expected))

    # ---- semantic bucket ----------------------------------------------------
    for key, text in _SEMANTIC_QUERIES.items():
        tag = _SEMANTIC_TAG_FIX.get(key, key)
        expected = _docs_with_tag(manifest, tag)
        if expected:
            queries.append(Query(f"sem_{tag}", "semantic", text, expected))

    return queries
