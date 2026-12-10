"""Search the chunks. Every search returns a ranked list of `Hit`s, so the pieces combine:

- vector_search: meaning ("capital expenditure" finds "Purchases of property, plant and
  equipment"). Exact pgvector search: 75k chunks is small enough to compare with every
  candidate in tens of milliseconds, so the eval measures the model, not an index's error.
- fts_search: Postgres full-text search, exact words ("PP&E", "EBITDA", "Upjohn").
- Bm25Index: keyword search with BM25 scoring, in memory.
- rrf: Reciprocal Rank Fusion, merges ranked lists from different searches.
- Reranker: a cross-encoder reads question and chunk *together* and rescores the candidates.

`docs` restricts a search to some reports (None = all 84): the user's chosen report, or the
reports `query_filter` reads from the question.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import psycopg
from psycopg.rows import tuple_row


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    doc_name: str
    page: int          # 0-based, same as FinanceBench evidence_page_num
    n_words: int
    score: float       # higher is better; scales differ between searches


# Every search is limited to the current workspace (app.workspace_id). For the web app,
# row-level security already does this; the explicit filter is a second wall, and it is the
# only one for the operator scripts, which connect as a superuser that bypasses RLS.
WORKSPACE = " AND c.workspace_id = current_workspace()"


def _tuples(conn: psycopg.Connection) -> psycopg.Cursor:
    """A cursor that returns plain tuples: the queries here read columns by position, and the
    web app's pool hands out connections that return dicts."""
    return conn.cursor(row_factory=tuple_row)


def _doc_clause(docs: Sequence[str] | None) -> str:
    return WORKSPACE + (" AND c.doc_name = ANY(%(docs)s)" if docs else "")


def vector_search(conn: psycopg.Connection, query_vec: str, index: str, strategy: str,
                  k: int, docs: Sequence[str] | None = None) -> list[Hit]:
    """Top-k chunks closest to the query vector (cosine). `index` is an embeddings key such
    as "bge-small" or "bge-small+meta" (see finrag.embed.index_key)."""
    sql = (
        "SELECT c.id, c.doc_name, c.page, c.n_words, 1 - (e.embedding <=> %(q)s::vector)"
        " FROM embeddings e JOIN chunks c ON c.id = e.chunk_id"
        " WHERE e.model = %(index)s AND c.strategy = %(strategy)s" + _doc_clause(docs)
        + " ORDER BY e.embedding <=> %(q)s::vector LIMIT %(k)s"
    )
    rows = _tuples(conn).execute(sql, {"q": query_vec, "index": index, "strategy": strategy,
                              "docs": list(docs) if docs else None, "k": k}).fetchall()
    return [Hit(*r) for r in rows]


def fts_search(conn: psycopg.Connection, question: str, strategy: str, k: int,
               docs: Sequence[str] | None = None) -> list[Hit]:
    """Postgres full-text search over header + text, any question word may match (OR).

    The question is turned into stemmed English lexemes without stop words, joined with OR:
    the default AND would need *every* word of a long question in one chunk, and find nothing.
    Ranking is ts_rank_cd (term frequency and proximity). It has no IDF: a rare word such as
    "Upjohn" counts no more than a common one such as "company". BM25 below has IDF.
    """
    sql = (
        "WITH q AS (SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS tsq"
        "           FROM unnest(to_tsvector('english', %(question)s)))"
        " SELECT c.id, c.doc_name, c.page, c.n_words, ts_rank_cd(c.tsv, q.tsq)"
        " FROM chunks c, q WHERE c.tsv @@ q.tsq AND c.strategy = %(strategy)s" + _doc_clause(docs)
        + " ORDER BY 5 DESC, c.id LIMIT %(k)s"
    )
    rows = _tuples(conn).execute(sql, {"question": question, "strategy": strategy,
                              "docs": list(docs) if docs else None, "k": k}).fetchall()
    return [Hit(*r) for r in rows]


class Bm25Index:
    """BM25 over one strategy's chunks, held in memory (bm25s, sparse matrices).

    BM25 = term frequency (saturating: the 10th "revenue" adds little) x IDF (rare words
    weigh more) / chunk length. It is the standard keyword ranking of search engines;
    Postgres' built-in ranking lacks the IDF part.
    """

    def __init__(self, conn: psycopg.Connection, strategy: str, meta: bool):
        import bm25s
        import numpy as np
        import Stemmer

        rows = _tuples(conn).execute("SELECT id, doc_name, page, n_words, header, text FROM chunks"
                            " WHERE strategy = %s AND workspace_id = current_workspace() ORDER BY id",
                            (strategy,)).fetchall()
        self._np, self._bm25s = np, bm25s
        self.ids = [r[0] for r in rows]
        self.meta = [(r[1], r[2], r[3]) for r in rows]
        self.doc_names = np.array([r[1] for r in rows])
        self.stemmer = Stemmer.Stemmer("english")
        corpus = [f"{r[4]}\n{r[5]}" if meta else r[5] for r in rows]
        tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.bm25 = bm25s.BM25()
        self.bm25.index(tokens, show_progress=False)
        self.vocab = tokens.vocab

    def search(self, question: str, k: int, docs: Sequence[str] | None = None) -> list[Hit]:
        np = self._np
        words = self._bm25s.tokenize([question], stopwords="en", stemmer=self.stemmer,
                                     return_ids=False, show_progress=False)[0]
        known = [w for w in words if w in self.vocab]
        if not known:
            return []
        scores = self.bm25.get_scores(known)
        if docs:
            scores = np.where(np.isin(self.doc_names, list(docs)), scores, -np.inf)
        top = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.ids[i], *self.meta[i], float(scores[i])) for i in top if scores[i] > 0]


def rrf(rankings: Sequence[Sequence[Hit]], k: int = 60) -> list[Hit]:
    """Reciprocal Rank Fusion: each list gives a chunk 1 / (k + rank); sum, sort.

    Only ranks are used, never raw scores, so a cosine similarity (0..1) and a BM25 score
    (0..30) can be merged without calibrating one against the other. k = 60 (the value from
    the original paper) keeps one list's #1 from outweighing agreement between lists.
    """
    fused: dict[int, float] = {}
    first: dict[int, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, 1):
            fused[hit.chunk_id] = fused.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
            first.setdefault(hit.chunk_id, hit)
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    return [replace(first[cid], score=fused[cid]) for cid in order]


class Reranker:
    """Cross-encoder: question and chunk go through the model together, so it can check that
    "FY2019 capital expenditure" matches *this* row of *this* year's table, which a vector
    (one per text, computed separately) cannot. Too slow for 28k chunks, fine for 50."""

    def __init__(self, hf_id: str = "BAAI/bge-reranker-v2-m3", max_length: int = 1024):
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(hf_id, max_length=max_length, device=device)
        if device == "cuda":
            self.model.model.half()

    def rerank(self, question: str, hits: Sequence[Hit], texts: dict[int, str]) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(question, texts[h.chunk_id]) for h in hits],
                                    batch_size=16, show_progress_bar=False)
        rescored = [replace(h, score=float(s)) for h, s in zip(hits, scores)]
        return sorted(rescored, key=lambda h: -h.score)
