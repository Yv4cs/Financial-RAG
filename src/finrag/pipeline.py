"""Named retrieval pipelines: one config per experiment, so every number in EXPERIMENTS.md
can be re-run by name (`scripts/eval_retrieval.py --pipelines hybrid-meta-rerank`).

A pipeline is: chunks of one strategy -> vector search and/or keyword search (each takes
`depth` candidates) -> fused with RRF when there are two -> optionally reranked -> top 50.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import psycopg
from psycopg.rows import tuple_row

from finrag.embed import MODELS, Embedder, index_key, to_pgvector
from finrag.retrieval import Bm25Index, Hit, Reranker, fts_search, rrf, vector_search


@dataclass(frozen=True)
class Pipeline:
    name: str
    strategy: str = "fixed"
    embedder: str | None = "bge-small"   # None: no vector search
    meta: bool = False                   # chunks embedded / keyword-indexed / reranked with their header
    keyword: str | None = None           # None, "fts" (Postgres) or "bm25"
    rerank: bool = False
    depth: int = 100                     # candidates taken from each search before fusion / rerank


PIPELINES = {p.name: p for p in [
    # M2 baselines (vector search, bge-small, chunk text only)
    Pipeline("vec-page", strategy="page"),
    Pipeline("vec-fixed"),
    Pipeline("vec-heading", strategy="heading"),
    # M3: metadata header on every chunk
    Pipeline("vec-meta", meta=True),
    # M3: keyword search alone, then hybrid
    Pipeline("fts-meta", embedder=None, meta=True, keyword="fts"),
    Pipeline("bm25-meta", embedder=None, meta=True, keyword="bm25"),
    Pipeline("hybrid-fts-meta", meta=True, keyword="fts"),
    Pipeline("hybrid-bm25-meta", meta=True, keyword="bm25"),
    # M3: reranker on the fused top 50
    Pipeline("hybrid-meta-rerank", meta=True, keyword="bm25", rerank=True, depth=50),
    Pipeline("vec-meta-rerank", meta=True, rerank=True, depth=50),
    Pipeline("vec-rerank", rerank=True, depth=50),   # same, without headers: what do they add?
    # M3: other embedding models
    Pipeline("vec-meta-qwen3", embedder="qwen3-0.6b", meta=True),
    Pipeline("vec-meta-bgem3", embedder="bge-m3", meta=True),
    # M3: the best embedder with the pieces that helped bge-small
    Pipeline("qwen3-meta-rerank", embedder="qwen3-0.6b", meta=True, rerank=True, depth=50),
    Pipeline("qwen3-hybrid-meta", embedder="qwen3-0.6b", meta=True, keyword="bm25"),
    Pipeline("qwen3-heading-meta", strategy="heading", embedder="qwen3-0.6b", meta=True),
]}

# The pipeline the product uses (chosen on dev in M3, tested once in M4): uploads are chunked
# and embedded for it (finrag.ingestion), and the chat searches with it.
PRODUCT = PIPELINES["vec-meta-qwen3"]


class Retriever:
    """Runs pipelines; loads each model or index once and reuses it across pipelines."""

    def __init__(self, conn: psycopg.Connection):
        self.conn = conn
        self._embedders: dict[str, Embedder] = {}
        self._bm25: dict[tuple[str, bool], Bm25Index] = {}
        self._reranker: Reranker | None = None
        self._qvec: dict[tuple[str, str], str] = {}

    def embedder(self, name: str) -> Embedder:
        if name not in self._embedders:
            self._embedders[name] = Embedder(MODELS[name])
        return self._embedders[name]

    def query_vector(self, model: str, question: str) -> str:
        if (model, question) not in self._qvec:
            self._qvec[(model, question)] = to_pgvector(self.embedder(model).queries([question])[0])
        return self._qvec[(model, question)]

    def bm25(self, strategy: str, meta: bool) -> Bm25Index:
        if (strategy, meta) not in self._bm25:
            self._bm25[(strategy, meta)] = Bm25Index(self.conn, strategy, meta)
        return self._bm25[(strategy, meta)]

    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    def texts(self, ids: Sequence[int], meta: bool) -> dict[int, str]:
        rows = self.conn.cursor(row_factory=tuple_row).execute(
            "SELECT id, header, text FROM chunks WHERE id = ANY(%s)", (list(ids),))
        return {i: f"{h}\n{t}" if meta else t for i, h, t in rows}

    def search(self, p: Pipeline, question: str, docs: Sequence[str] | None, k: int = 50) -> list[Hit]:
        rankings = []
        if p.embedder:
            qv = self.query_vector(p.embedder, question)
            rankings.append(vector_search(self.conn, qv, index_key(p.embedder, p.meta), p.strategy, p.depth, docs))
        if p.keyword == "fts":
            rankings.append(fts_search(self.conn, question, p.strategy, p.depth, docs))
        elif p.keyword == "bm25":
            rankings.append(self.bm25(p.strategy, p.meta).search(question, p.depth, docs))
        hits = rankings[0] if len(rankings) == 1 else rrf(rankings)
        if p.rerank:
            hits = hits[:p.depth]
            hits = self.reranker().rerank(question, hits, self.texts([h.chunk_id for h in hits], p.meta))
        return hits[:k]
