"""Lexical retrieval over the SHL catalog (BM25 / Okapi).

We evaluated hybrid BM25 + dense embeddings (bge-small) and found BM25 alone gave a
*higher* pool ceiling on the sample traces (0.862 vs 0.812) — SHL assessment names are
intensely keyword-driven (Java, SQL, Docker, OPQ...), so lexical matching excels and
the dense signal only diluted the ranking. Dropping the embedding model also removes
onnxruntime, which OOM'd on a 512 MB instance. Net: better recall, ~100 MB RSS, faster.
Targeted per-facet queries (see `search_many`) recover the recall a single dense pass
would otherwise add.
"""
from __future__ import annotations

import re
import threading

from rank_bm25 import BM25Okapi

from .catalog import Assessment, get_catalog

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """BM25 lexical retriever over the catalog. (Name kept for import stability.)"""

    def __init__(self, assessments: list[Assessment] | None = None):
        self.assessments: list[Assessment] = list(assessments or get_catalog())
        self._corpus_tokens = [_tokenize(a.search_text) for a in self.assessments]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def warmup(self) -> None:
        """No-op: the BM25 index is built eagerly in __init__ (cheap)."""

    def search(self, query: str, top_k: int = 25) -> list[tuple[Assessment, float]]:
        query = (query or "").strip()
        if not query:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(self.assessments[i], float(scores[i])) for i in ranked]

    def search_many(self, queries: list[str], per_query: int = 15,
                    limit: int = 30) -> list[Assessment]:
        """Union results of several per-facet queries, keeping best score per item.

        One query per skill/constraint recovers role-specific items that a single
        concatenated query crowds out.
        """
        best: dict[str, tuple[Assessment, float]] = {}
        for q in queries:
            for a, score in self.search(q, top_k=per_query):
                if a.url not in best or score > best[a.url][1]:
                    best[a.url] = (a, score)
        ranked = sorted(best.values(), key=lambda t: -t[1])
        return [a for a, _ in ranked[:limit]]

    def by_name(self, name: str) -> Assessment | None:
        target = name.strip().lower()
        for a in self.assessments:
            if a.name.lower() == target:
                return a
        return None

    def by_url(self, url: str) -> Assessment | None:
        for a in self.assessments:
            if a.url == url:
                return a
        return None


_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                _retriever = HybridRetriever()
    return _retriever
