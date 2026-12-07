# Experiment log

Every experiment records: date, what changed, which data, result, decision.

## 2026-12-04: Data (M0), $0

- FinanceBench open sample: 150 questions over 84 PDFs, 32 companies (64 10-K, 8 10-Q, 6 8-K, 6 earnings releases). 115 questions have one evidence page, 31 have two, 4 have three.
- Split (seed 20261204, stratified by question type): **dev 50 questions over 38 documents, test 100 over 61**. Fixed in `eval/split.json`.
- Evidence page numbers are given for every question, so retrieval is scored without any LLM call.

## 2026-12-06: Ingestion (M1), $0

**Page numbering.** FinanceBench `evidence_page_num` is the 0-based PDF page index (checked: Best Buy FY2019 inventories "5,409" are on index 51 and on neither neighbour). The same page is page 52 in a PDF viewer, and the company printed "50" at its foot. Chunks store the 0-based index; the UI will show index + 1.

**Normalisation.** NFKC (non-breaking spaces `\xa0`, frequent in these PDFs, become spaces; ligatures become letters), Unicode dashes and minus become "-", curly quotes become straight, NUL bytes removed. Without this, a keyword search for "Merchandise inventories" does not match the PDF's "Merchandise\xa0inventories".

**Table extraction: plain vs layout.** 11 hand-labelled table rows on dev evidence pages (`eval/table_checks.json`, never test), `scripts/compare_extraction.py`:

| Extraction | Row label and value on one line | Fixed chunk holds label + value + year header | Heading chunk holds all three |
|---|---|---|---|
| plain (PyMuPDF default) | 0/11 | 11/11 | 9/11 |
| **layout** (rows rebuilt from words) | **11/11** | 11/11 | 10/11 |

- Plain mode puts every cell on its own line, so "5,409" is 15 lines below its column header "February 2, 2019". The fixed chunks still contain all the pieces only because a 300-word chunk usually holds the whole statement; the model would still have to work out which number belongs to which column.
- PyMuPDF's `sort=True` was tried first as the layout mode: rows stayed intact but on 6 pages of the checked documents it glued a number to the next column's word ("(4,970)net"), which breaks keyword search for both. Replaced by rebuilding rows from individual words: **0 pages** where the two modes keep different words.
- **Decision: layout extraction** for all ingestion.
- Heading-chunk failure (both modes): Coca-Cola FY2022 cash-flow statement. "Dividends (7,616)" sits under "Financing Activities", while the year header "2022 2021 2020" is only in the first section. That chunk can be found, but cannot say which year (7,616) belongs to. Candidate fix to measure in M3: repeat the table title and column header at the top of every chunk (metadata header).

**Ingestion run** (`scripts/ingest.py`, layout, 56 s on CPU, re-run gives the same 75,249 chunks):

| Strategy | Chunks | Median words | p90 | Max |
|---|---|---|---|---|
| page | 11,948 | 513 | 840 | 1,982 |
| fixed (300 words, 50 overlap, cut between lines) | 28,242 | 283 | 298 | 300 |
| heading (bold headings, sections over 300 words split) | 35,059 | 175 | 294 | 300 |

- 84 documents, 12,013 pages; 65 pages have no text layer (29 of them in WALMART_2019_10K, likely scanned images). All **63 dev evidence pages have text**, so no OCR is needed for now.
- Bug found by the stats and fixed: overlap plus a long line pushed fixed chunks up to 499 words; overlap is now dropped when it would exceed the size (test added).
- **Note for M2:** page chunks have a median of 513 words, roughly 700+ tokens with numbers, above bge-small's 512-token limit. Text past the limit is silently ignored by the embedding, so M2 must count real tokens and either use a long-context model for page chunks or report the truncation.
