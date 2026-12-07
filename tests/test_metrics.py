from finrag.embed import to_pgvector
from finrag.metrics import first_hit_rank, hit_at_k, recall_at_k, recall_at_words, reciprocal_rank

GOLD_ONE = {("BESTBUY_2019_10K", 51)}
GOLD_TWO = {("BESTBUY_2019_10K", 51), ("BESTBUY_2019_10K", 53)}


def ranked(*pages):
    return [("BESTBUY_2019_10K", p) for p in pages]


def test_first_hit_rank_is_one_based_and_none_when_missing():
    assert first_hit_rank(ranked(51, 3), GOLD_ONE) == 1
    assert first_hit_rank(ranked(7, 3, 51), GOLD_ONE) == 3
    assert first_hit_rank(ranked(7, 3), GOLD_ONE) is None


def test_neighbouring_page_does_not_count():
    # Off-by-one is the classic page bug: page 52 in a PDF viewer is index 51, not 52.
    assert recall_at_k(ranked(50, 52), GOLD_ONE, 5) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(ranked(7, 51), GOLD_ONE) == 0.5
    assert reciprocal_rank(ranked(7, 8), GOLD_ONE) == 0.0


def test_recall_counts_each_gold_page_once_even_when_several_chunks_hit_it():
    assert recall_at_k(ranked(51, 51, 51), GOLD_TWO, 5) == 0.5
    assert recall_at_k(ranked(51, 9, 53), GOLD_TWO, 3) == 1.0
    assert recall_at_k(ranked(51, 9, 53), GOLD_TWO, 2) == 0.5


def test_hit_needs_only_one_gold_page_within_k():
    assert hit_at_k(ranked(9, 53), GOLD_TWO, 2) == 1.0
    assert hit_at_k(ranked(9, 10, 53), GOLD_TWO, 2) == 0.0


def test_recall_at_words_takes_chunks_until_the_budget_is_spent():
    pages, words = ranked(7, 8, 51), [600, 600, 600]
    assert recall_at_words(pages, words, GOLD_ONE, 1000) == 0.0   # 7 and 8 read: 1,200 words
    assert recall_at_words(pages, words, GOLD_ONE, 1201) == 1.0   # still under budget after two chunks
    small = ranked(7, 8, 9, 51), [200, 200, 200, 200]
    assert recall_at_words(*small, GOLD_ONE, 1000) == 1.0         # four small chunks fit the same budget


def test_same_page_number_in_another_report_is_not_a_hit():
    assert recall_at_k([("BESTBUY_2018_10K", 51)], GOLD_ONE, 5) == 0.0


def test_to_pgvector_format():
    assert to_pgvector([0.5, -1.0, 0.25]) == "[0.5,-1,0.25]"


def test_rrf_rewards_agreement_between_lists():
    from finrag.retrieval import Hit, rrf

    def h(cid, score=1.0):
        return Hit(cid, "DOC", cid, 100, score)

    vector = [h(1, 0.9), h(2, 0.8), h(3, 0.7)]
    keyword = [h(3, 25.0), h(4, 20.0), h(1, 5.0)]
    fused = rrf([vector, keyword])
    assert [x.chunk_id for x in fused] == [1, 3, 2, 4]  # 1 and 3 are in both lists
    assert abs(fused[0].score - (1 / 61 + 1 / 63)) < 1e-12
    assert rrf([vector]) == [h(1, 1 / 61), h(2, 1 / 62), h(3, 1 / 63)]
