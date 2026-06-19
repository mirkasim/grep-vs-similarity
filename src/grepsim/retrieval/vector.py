"""Vector backend: local sentence-transformers embeddings + FAISS cosine search.

Local model (all-MiniLM-L6-v2) means zero API dollars but real compute, disk and
indexing time — the "infrastructure" the thesis says you should defer until your
query workload actually needs it. We embed whole documents; they're short
enough that chunking buys little here.
"""

from __future__ import annotations

import time
from pathlib import Path

from .base import Retriever, SearchHit, BuildStats

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class VectorRetriever(Retriever):
    name = "vector"

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self.model = None
        self.index = None
        self.doc_ids: list[str] = []
        self._dim = 0

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
        return self.model

    def build(self, corpus_dir: Path, docs: dict[str, str]) -> BuildStats:
        import numpy as np
        import faiss

        model = self._load_model()
        t0 = time.perf_counter()
        self.doc_ids = list(docs.keys())
        texts = [docs[d] for d in self.doc_ids]
        emb = model.encode(texts, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False)
        emb = emb.astype("float32")
        self._dim = emb.shape[1]
        self.index = faiss.IndexFlatIP(self._dim)  # cosine via normalized inner product
        self.index.add(emb)
        build_s = time.perf_counter() - t0
        index_bytes = emb.nbytes  # float32 vectors stored in the flat index
        return BuildStats(self.name, build_s, index_bytes=index_bytes,
                          embedding_calls=len(texts))

    def search(self, query: str, k: int) -> list[SearchHit]:
        assert self.index is not None and self.model is not None
        import numpy as np

        q = self.model.encode([query], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False).astype("float32")
        scores, idx = self.index.search(q, min(k, len(self.doc_ids)))
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            out.append(SearchHit(self.doc_ids[i], float(s)))
        return out
