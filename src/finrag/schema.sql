-- Schema. Safe to run again (IF NOT EXISTS everywhere).
-- Full-text search (M3) is added by that milestone.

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

-- M3: metadata header ("Nike 10-K annual report, fiscal year 2019 | Consolidated Balance
-- Sheets") and Postgres full-text search over header + text. The tsvector is computed by
-- Postgres itself on every insert, so it can never drift from the text.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS header text;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', coalesce(header, '') || ' ' || text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin (tsv);

-- M2: one row per (model, chunk). Several models live side by side so M3 can compare them.
-- `vector` without a size accepts any dimension; there is no approximate index yet, so search
-- is exact (75k rows is small). Re-ingesting a document deletes its chunks and, by cascade,
-- their embeddings; scripts/embed.py then fills in whatever is missing.
CREATE TABLE IF NOT EXISTS embeddings (
    model      text    NOT NULL,            -- short name from finrag.embed.MODELS, e.g. bge-small
    chunk_id   bigint  NOT NULL REFERENCES chunks ON DELETE CASCADE,
    embedding  vector  NOT NULL,
    n_tokens   int     NOT NULL,            -- tokens in the whole chunk, by this model's tokenizer
    truncated  boolean NOT NULL,            -- n_tokens > the model's limit: the tail was never embedded
    PRIMARY KEY (model, chunk_id)
);
