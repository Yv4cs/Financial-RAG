# Experiment log

Every experiment records: date, what changed, which data, result, decision.

## 2026-12-04: Data (M0), $0

- FinanceBench open sample: 150 questions over 84 PDFs, 32 companies (64 10-K, 8 10-Q, 6 8-K, 6 earnings releases). 115 questions have one evidence page, 31 have two, 4 have three.
- Split (seed 20261204, stratified by question type): **dev 50 questions over 38 documents, test 100 over 61**. Fixed in `eval/split.json`.
- Evidence page numbers are given for every question, so retrieval is scored without any LLM call.
