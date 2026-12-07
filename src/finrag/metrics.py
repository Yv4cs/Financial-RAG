"""Retrieval metrics against FinanceBench evidence pages. Pure functions, no database.

A question's gold set is its evidence pages: {(doc_name, 0-based page)}. A retrieved chunk
"hits" when it lies on one of those pages. Ranks are counted in chunks, because chunks are
what the answering model will read.

- recall@k: share of the gold pages that appear in the top k chunks. A question that needs
  two pages (e.g. two years' figures) only gets 1.0 when both are found.
- hit@k: at least one gold page in the top k (more forgiving).
- reciprocal rank: 1 / rank of the first chunk on a gold page, 0 if none was retrieved.
  Its mean (MRR) rewards putting the evidence at the very top, not just somewhere in the k.
"""

from collections.abc import Iterable, Sequence

Page = tuple[str, int]


def pages_of(hits: Iterable) -> list[Page]:
    return [(h.doc_name, h.page) for h in hits]


def recall_at_k(ranked: Sequence[Page], gold: set[Page], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold)


def recall_at_words(ranked: Sequence[Page], words: Sequence[int], gold: set[Page], budget: int) -> float:
    """Recall when the answering model may read about `budget` words of context.

    Chunks are taken in rank order while the words read so far are under the budget (the
    last chunk may overshoot). Top-k is unfair across chunk sizes: 5 page chunks are about
    2,200 words, 5 heading chunks about 1,000. A word budget compares them at equal cost.
    """
    taken, read = [], 0
    for page, n in zip(ranked, words):
        if read >= budget:
            break
        taken.append(page)
        read += n
    return len(gold & set(taken)) / len(gold)


def hit_at_k(ranked: Sequence[Page], gold: set[Page], k: int) -> float:
    return float(bool(gold & set(ranked[:k])))


def first_hit_rank(ranked: Sequence[Page], gold: set[Page]) -> int | None:
    """1-based rank of the first chunk on a gold page, None if not retrieved."""
    return next((i for i, p in enumerate(ranked, 1) if p in gold), None)


def reciprocal_rank(ranked: Sequence[Page], gold: set[Page]) -> float:
    rank = first_hit_rank(ranked, gold)
    return 1.0 / rank if rank else 0.0
