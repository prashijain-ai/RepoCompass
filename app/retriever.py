"""Day 1 - retrieval: BM25, local dense embeddings, and Reciprocal Rank Fusion (RRF).

Three modes share one index so the Recall@5 ablation is a one-line switch:
    retriever.search("where is auth handled?", k=5, mode="bm25" | "dense" | "hybrid")

BM25 and the embedding model are loaded lazily, so BM25-only runs never import torch.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .ingest import Chunk

Mode = Literal["bm25", "dense", "hybrid"]

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # ~90 MB, fine on free CPU
RRF_K = 60   # standard RRF constant
POOL = 50    # candidates taken from each ranker before fusion

_STOP = {
    "the", "is", "are", "of", "to", "in", "on", "for", "and", "or", "an", "it", "this",
    "that", "what", "where", "which", "how", "does", "do", "can", "with", "from", "by",
    "as", "be", "at", "me", "my", "i", "there", "any",
}
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize(text: str) -> list[str]:
    """Code-aware tokens: snake_case and camelCase are split, and the camelCase whole is kept."""
    out: list[str] = []
    for raw in _NON_ALNUM.split(text):
        if not raw:
            continue
        parts = _CAMEL.sub(" ", raw).split()
        cand = [raw.lower()] if len(parts) > 1 else []
        cand += [p.lower() for p in parts]
        out.extend(t for t in cand if len(t) >= 2 and t not in _STOP)
    return out


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankers of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int  # 1-based


def top_files(hits: list[Hit]) -> list[str]:
    """Distinct file paths in rank order (use this for file-level Recall@k)."""
    seen: list[str] = []
    for h in hits:
        if h.chunk.path not in seen:
            seen.append(h.chunk.path)
    return seen


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], model_name: str = DEFAULT_MODEL, query_prefix: str = ""):
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        self.model_name = model_name
        self.query_prefix = query_prefix  # e.g. bge models want an instruction prefix
        self._bm25 = None
        self._model = None
        self._emb: np.ndarray | None = None

    # -- lazy indexes ------------------------------------------------------- #
    def _ensure_bm25(self):
        if self._bm25 is None:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi([tokenize(c.index_text) for c in self.chunks])
        return self._bm25

    def _ensure_dense(self):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            self._model.max_seq_length = 384
            self._emb = self._model.encode(
                [c.index_text for c in self.chunks],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return self._model, self._emb

    def warm(self) -> None:
        """Build both indexes now, so the first user query isn't the slow one."""
        self._ensure_bm25()
        self._ensure_dense()

    # -- single rankers ----------------------------------------------------- #
    def _bm25_ranking(self, query: str, pool: int):
        tokens = tokenize(query)
        if not tokens:
            return [], np.zeros(len(self.chunks))
        scores = self._ensure_bm25().get_scores(tokens)
        order = np.argsort(-scores)[:pool]
        return [int(i) for i in order if scores[i] > 0], scores  # drop zero-overlap chunks

    def _dense_ranking(self, query: str, pool: int):
        model, emb = self._ensure_dense()
        q = model.encode([self.query_prefix + query], normalize_embeddings=True, show_progress_bar=False)[0]
        sims = emb @ q  # cosine similarity (both sides are normalised)
        order = np.argsort(-sims)[:pool]
        return [int(i) for i in order], sims

    # -- public API --------------------------------------------------------- #
    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> list[Hit]:
        if mode == "bm25":
            ranking, scores = self._bm25_ranking(query, k)
        elif mode == "dense":
            ranking, scores = self._dense_ranking(query, k)
        elif mode == "hybrid":
            b_rank, _ = self._bm25_ranking(query, POOL)
            d_rank, _ = self._dense_ranking(query, POOL)
            scores = rrf_fuse([b_rank, d_rank])
            ranking = sorted(scores, key=scores.get, reverse=True)[:k]
        else:
            raise ValueError(f"unknown mode: {mode!r}")
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(ranking[:k])]
