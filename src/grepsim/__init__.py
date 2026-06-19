"""grep-vs-similarity: an empirical comparison of lexical vs vector retrieval.

The thesis under test (after Karpathy's note): plain text + grep/BM25 is good
enough at small-to-medium scale and for exact/keyword query workloads, and you
only *need* embedding-based vector search once queries become genuinely
semantic/paraphrased. This package locates where that line falls.
"""

__version__ = "0.1.0"
