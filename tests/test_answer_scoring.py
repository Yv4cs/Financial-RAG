from finrag.answer import Source, cited_pages, cost_usd, final_answer, is_not_found, search_result_block
from finrag.scoring import Number, first_number, numbers_match, parse_gold_number

SOURCES = [Source(1, "3M_2018_10K", 59, "3M 10-K annual report, fiscal year 2018 | Cash flows", "..."),
           Source(2, "3M_2018_10K", 60, "3M 10-K annual report, fiscal year 2018", "...")]


def test_search_result_shows_the_viewer_page_not_the_database_index():
    block = search_result_block(SOURCES[0])
    assert block["source"] == "3M_2018_10K.pdf#page=60"
    assert block["title"].endswith("(page 60)")
    assert block["citations"] == {"enabled": True}


def test_final_answer_takes_the_last_line_and_tolerates_markdown():
    assert final_answer("Reasoning...\nFinal answer: $1,577 million") == "$1,577 million"
    assert final_answer("x\n**Final answer:** NOT FOUND\n") == "NOT FOUND"
    assert final_answer("Final answer: 1\nmore\nFinal answer: 2") == "2"
    assert final_answer("no final line") is None
    assert is_not_found("NOT FOUND") and not is_not_found("$5") and not is_not_found(None)


def test_cited_pages_map_citations_back_to_chunks():
    response = {"content": [
        {"type": "text", "text": "Capex was 1,577", "citations": [
            {"type": "search_result_location", "search_result_index": 1},
            {"type": "search_result_location", "search_result_index": 0},
            {"type": "search_result_location", "search_result_index": 1}]},
        {"type": "text", "text": "\nFinal answer: 1577"}]}
    assert cited_pages(response, SOURCES) == [("3M_2018_10K", 60), ("3M_2018_10K", 59)]


def test_cost_counts_cache_reads_and_writes():
    usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
             "cache_creation_input_tokens": 1_000_000, "cache_read_input_tokens": 1_000_000}
    assert abs(cost_usd("claude-haiku-5-5", usage) - (0.10 + 0.50 + 0.125 + 0.01)) < 1e-9


def test_gold_numbers_only_when_the_answer_is_just_a_number():
    assert parse_gold_number("$1577.00") == Number(1577.0, False, 2)
    assert parse_gold_number("101.5%") == Number(101.5, True, 1)
    assert parse_gold_number("24.26") == Number(24.26, False, 2)
    assert parse_gold_number("Yes, it's spinning off Upjohn.") is None
    assert parse_gold_number("JnJ sold its inventory 2.7 times in FY2022.") is None


def test_first_number_reads_currency_commas_percent_and_parentheses():
    assert first_number("$1,577 million") == Number(1577.0, False)
    assert first_number("(4.2%)") == Number(-4.2, True)
    assert first_number("-0.5") == Number(-0.5, False)
    assert first_number("NOT FOUND") is None


def test_numbers_match_within_one_percent_and_across_percent_forms():
    gold = parse_gold_number("24.26")
    assert numbers_match(first_number("24.3"), gold)
    assert not numbers_match(first_number("25.0"), gold)
    pct = parse_gold_number("101.5%")
    assert numbers_match(first_number("1.015"), pct)
    assert numbers_match(first_number("101.5%"), pct)
    assert not numbers_match(first_number("1.5"), pct)


def test_partial_answer_mentioning_not_found_is_not_a_refusal():
    assert is_not_found("NOT FOUND (only FY2023 is shown)")
    assert not is_not_found("Yes for 2022; 2021 and 2020 disclosures are NOT FOUND.")


def test_gold_rounded_to_two_decimals_accepts_what_rounds_to_it():
    assert numbers_match(first_number("1.42%"), parse_gold_number("0.01"))
    assert numbers_match(first_number("-1.53%"), parse_gold_number("-0.02"))
    assert not numbers_match(first_number("0.389 billion"), parse_gold_number("$0.40"))
    assert not numbers_match(first_number("2.5%"), parse_gold_number("0.01"))
