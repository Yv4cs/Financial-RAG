from finrag.chunking import by_heading, by_page, fixed, split_lines
from finrag.pdf import Page, normalize


def words(texts):
    return [w for t in texts for w in t.split()]


def test_normalize_spaces_dashes_quotes_and_nul():
    raw = "Merchandise\xa0inventories     5,409 \n\n  Shareholders’ Equity — none\x00 "
    assert normalize(raw) == "Merchandise inventories  5,409\nShareholders' Equity - none"


def test_split_lines_never_loses_or_reorders_text_without_overlap():
    lines = [f"line {i} " + "word " * (i % 7) for i in range(200)]
    chunks = split_lines(lines, size=40, overlap=0)
    assert words(chunks) == words(lines)
    assert all(len(c.split()) <= 40 for c in chunks)


def test_split_lines_keeps_lines_whole():
    lines = ["Merchandise inventories  5,409  5,209"] * 30
    for c in split_lines(lines, size=20, overlap=5):
        assert all(line == lines[0] for line in c.splitlines())


def test_split_lines_overlap_repeats_the_tail_of_the_previous_chunk():
    lines = [f"a{i} b{i} c{i} d{i} e{i}" for i in range(40)]  # 5 words per line
    chunks = split_lines(lines, size=25, overlap=10)
    for prev, nxt in zip(chunks, chunks[1:]):
        carried = nxt.splitlines()[:2]
        assert prev.splitlines()[-2:] == carried
    # every original line still appears, in order, once overlap lines are dropped
    seen = []
    for c in chunks:
        for line in c.splitlines():
            if not seen or line not in seen:
                seen.append(line)
    assert seen == lines


def test_overlap_never_pushes_a_chunk_over_size():
    lines = ["short line here"] * 5 + ["long " * 290] + ["tail words"] * 40 + ["long " * 299]
    chunks = split_lines(lines, size=300, overlap=50)
    assert max(len(c.split()) for c in chunks) <= 300
    assert "".join(lines).count("long") == "".join(chunks).count("long")  # long lines never repeated


def test_split_lines_cuts_a_single_very_long_line():
    chunks = split_lines(["x " * 95], size=40, overlap=0)
    assert [len(c.split()) for c in chunks] == [40, 40, 15]


def test_every_chunk_keeps_its_page_index():
    pages = [Page(7, "alpha beta\ngamma"), Page(8, ""), Page(9, "delta")]
    assert [(c.page, c.text) for c in by_page(pages)] == [(7, "alpha beta\ngamma"), (9, "delta")]
    assert {c.page for c in fixed(pages, size=2, overlap=1)} == {7, 9}


def test_by_heading_keeps_title_dates_and_first_rows_together():
    text = "\n".join([
        "Table of Contents",
        "Consolidated Balance Sheets",
        "$ in millions",
        "February 2, 2019  February 3, 2018",
        "Assets",
        "Current assets",
        "Cash and cash equivalents  $ 1,980  $ 1,101",
        "Merchandise inventories  5,409  5,209",
        *[f"Line item number {i}  {i},000  {i},100" for i in range(10)],
        "Property and equipment",
        "Land and buildings  637  623",
    ])
    headings = {"Consolidated Balance Sheets", "Assets", "Current assets", "Property and equipment"}
    chunks = by_heading([Page(51, text, headings)])
    first = chunks[0]
    assert "February 2, 2019" in first.text and "Merchandise inventories  5,409" in first.text
    assert first.section == "Consolidated Balance Sheets"
    assert chunks[-1].section == "Property and equipment"
    assert words(c.text for c in chunks) == text.split()


def test_by_heading_carries_section_to_next_page():
    pages = [Page(1, "Item 7. MD&A\n" + "text " * 40, {"Item 7. MD&A"}), Page(2, "more text here")]
    assert by_heading(pages)[-1].section == "Item 7. MD&A"
