"""Checks on the real FinanceBench PDFs. Skipped when the data is not downloaded."""

from collections import Counter

import pymupdf
import pytest

from finrag.documents import PDF_DIR, load_documents
from finrag.pdf import extract_page, read_pages

BESTBUY = PDF_DIR / "BESTBUY_2019_10K.pdf"
needs_data = pytest.mark.skipif(not BESTBUY.exists(), reason="run scripts/download_data.py first")


@needs_data
def test_page_index_matches_financebench_evidence_numbering():
    pages = read_pages(BESTBUY, headings=False)
    assert len(pages) == 107
    assert pages[51].index == 51
    assert "Merchandise inventories  5,409  5,209" in pages[51].text   # evidence_page_num 51
    assert "5,409" not in pages[50].text and "5,409" not in pages[52].text


@needs_data
def test_layout_keeps_every_word_of_plain_extraction():
    with pymupdf.open(BESTBUY) as doc:
        for page in doc:
            assert Counter(extract_page(page, "plain").split()) == Counter(extract_page(page, "layout").split())


@needs_data
def test_headings_found_but_column_dates_excluded():
    page = read_pages(BESTBUY)[51]
    assert {"Consolidated Balance Sheets", "Current assets"} <= page.headings
    assert "February 2, 2019" not in page.headings and "Table of Contents" not in page.headings


@needs_data
def test_all_84_documents_have_metadata_and_a_pdf():
    docs = load_documents()
    assert len(docs) == 84
    assert all(d.pdf.exists() for d in docs)
    bestbuy = next(d for d in docs if d.doc_name == "BESTBUY_2019_10K")
    assert (bestbuy.company, bestbuy.doc_type, bestbuy.fiscal_year) == ("Best Buy", "10k", 2019)
