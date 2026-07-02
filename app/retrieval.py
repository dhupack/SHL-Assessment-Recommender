"""Hybrid retrieval over the SHL catalog: BM25 (lexical) + dense embeddings.

Both retrievers rank all 377 assessments for a query; we fuse the two rankings
with Reciprocal Rank Fusion (RRF), which is robust to the two scorers being on
different scales. At 377 items a brute-force cosine is instant, so we skip a
dedicated ANN index (FAISS/Chroma) to keep dependencies and memory light.
"""
from __future__ import annotations

import os
import re
import threading

import numpy as np
from rank_bm25 import BM25Okapi

from .catalog import Assessment, get_catalog

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EMBED_MODEL = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _rrf(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


class HybridRetriever:
    """Thread-safe, lazily-initialized hybrid retriever."""

    def __init__(self, assessments: list[Assessment] | None = None):
        self.assessments: list[Assessment] = list(assessments or get_catalog())
        self._corpus_tokens = [_tokenize(a.search_text) for a in self.assessments]
        self._bm25 = BM25Okapi(self._corpus_tokens)
        self._embed_model = None
        self._doc_embeddings: np.ndarray | None = None
        self._lock = threading.Lock()

    # -- dense side -------------------------------------------------------
    def _ensure_embeddings(self) -> None:
        if self._doc_embeddings is not None:
            return
        with self._lock:
            if self._doc_embeddings is not None:
                return
            from fastembed import TextEmbedding

            # threads=1 keeps onnxruntime's per-thread memory arenas from ballooning
            # RSS (~2.6 GB default -> ~250 MB); required to fit a 512 MB instance.
            model = TextEmbedding(model_name=_EMBED_MODEL, threads=1)
            # parallel=1 disables fastembed's multiprocessing, which would otherwise
            # fork a worker per CPU core for this batch — each loading its own
            # onnxruntime copy and spiking RSS to ~2.6 GB. Single-process keeps it
            # ~160 MB, well within a 512 MB instance.
            vecs = np.array(
                list(model.embed((a.search_text for a in self.assessments), parallel=1)),
                dtype=np.float32)
            # Normalize once so cosine == dot product.
            vecs /= (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
            self._embed_model = model
            self._doc_embeddings = vecs

    def _dense_scores(self, query: str) -> np.ndarray:
        self._ensure_embeddings()
        q = np.array(next(iter(self._embed_model.embed([query]))), dtype=np.float32)
        q /= (np.linalg.norm(q) + 1e-9)
        return self._doc_embeddings @ q

    # -- public API -------------------------------------------------------
    def warmup(self) -> None:
        """Force model load + document embedding (call at startup)."""
        self._ensure_embeddings()

    def search(self, query: str, top_k: int = 25) -> list[tuple[Assessment, float]]:
        query = (query or "").strip()
        if not query:
            return []

        bm25_scores = self._bm25.get_scores(_tokenize(query))
        dense_scores = self._dense_scores(query)

        # Convert each score vector into ranks (0 = best), then RRF-fuse.
        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)
        bm25_rank = np.empty(len(self.assessments), dtype=int)
        dense_rank = np.empty(len(self.assessments), dtype=int)
        bm25_rank[bm25_order] = np.arange(len(self.assessments))
        dense_rank[dense_order] = np.arange(len(self.assessments))

        fused = np.array([
            _rrf(int(bm25_rank[i])) + _rrf(int(dense_rank[i]))
            for i in range(len(self.assessments))
        ])
        top = np.argsort(-fused)[:top_k]
        return [(self.assessments[i], float(fused[i])) for i in top]

    def search_many(self, queries: list[str], per_query: int = 15,
                    limit: int = 30) -> list[Assessment]:
        """Union results of several queries, keeping best fused score per item.

        Targeted per-facet queries (one per skill/constraint) recover role-specific
        items a single concatenated query crowds out.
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
