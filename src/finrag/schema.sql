-- M1 schema. Safe to run again (IF NOT EXISTS everywhere).
-- Columns for vectors (M2) and full-text search (M3) are added by those milestones, because
-- the vector size depends on the embedding model that M3 picks.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_name     text PRIMARY KEY,          -- e.g. BESTBUY_2019_10K (also the PDF file name)
    company      text NOT NULL,
    doc_type     text NOT NULL,             -- 10k, 10q, 8k, earnings
    fiscal_year  int  NOT NULL,
    sector       text,
    page_count   int  NOT NULL,
    extraction   text NOT NULL,             -- plain or layout: how the text was read
    ingested_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id        bigserial PRIMARY KEY,
    doc_name  text NOT NULL REFERENCES documents ON DELETE CASCADE,
    strategy  text NOT NULL,                -- page, fixed or heading
    page      int  NOT NULL,                -- 0-based page index: the citation (viewer page = page + 1)
    seq       int  NOT NULL,                -- order of the chunk within its page
    section   text,                         -- nearest heading above the chunk, if known
    text      text NOT NULL,
    n_words   int  NOT NULL,
    UNIQUE (doc_name, strategy, page, seq)
);

CREATE INDEX IF NOT EXISTS chunks_strategy_doc ON chunks (strategy, doc_name);
