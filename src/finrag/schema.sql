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

-- =============================================================================================
-- M5: workspaces (tenants), users, conversations, and row-level security.
--
-- How the tenant wall works:
-- * Every tenant table has workspace_id. Its default is current_workspace(): the value of the
--   per-transaction setting app.workspace_id. The app sets it first thing in every request
--   (SET LOCAL), so inserts land in the right workspace without the code passing it, and an
--   insert with no workspace set fails (NOT NULL) instead of landing in the wrong place.
-- * Row-level security policies show and accept only rows of current_workspace(). The app
--   connects as finrag_app, which is not the owner and not a superuser, so the policies apply
--   to every query it runs, including one that forgets "WHERE workspace_id = ...".
-- * FORCE ROW LEVEL SECURITY applies the policies to the table owner too. A superuser (the
--   docker user "finrag", used by the ingest/eval scripts) still bypasses them: that is why
--   the app must never connect as finrag.
-- * Composite foreign keys (doc_name, workspace_id) etc. make it impossible for a chunk to
--   sit in a different workspace than its document, even through a bug.
-- The 84 FinanceBench reports belong to a fixed demo workspace; the existing rows get it.
-- =============================================================================================

CREATE OR REPLACE FUNCTION current_workspace() RETURNS uuid
    LANGUAGE sql STABLE AS $$ SELECT nullif(current_setting('app.workspace_id', true), '')::uuid $$;

CREATE TABLE IF NOT EXISTS workspaces (
    id                uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name              text NOT NULL,
    is_demo           boolean NOT NULL DEFAULT false,     -- FinanceBench reports: read-only
    daily_budget_usd  numeric(10, 4) NOT NULL DEFAULT 1,  -- Claude spend per UTC day (M6)
    created_at        timestamptz NOT NULL DEFAULT now()
);
INSERT INTO workspaces (id, name, is_demo)
VALUES ('00000000-0000-0000-0000-000000000001', 'FinanceBench demo', true)
ON CONFLICT (id) DO NOTHING;

-- documents: uploaded documents get doc_name 'u_<uuid hex>' (globally unique); the name the
-- user sees is title. FinanceBench documents keep their names.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS workspace_id uuid NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001' REFERENCES workspaces ON DELETE CASCADE;
ALTER TABLE documents ALTER COLUMN workspace_id SET DEFAULT current_workspace();
ALTER TABLE documents ADD COLUMN IF NOT EXISTS title text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'ready';  -- queued, processing, ready, failed
ALTER TABLE documents ADD COLUMN IF NOT EXISTS error text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS file_path text;      -- relative to the storage root
ALTER TABLE documents ADD COLUMN IF NOT EXISTS uploaded_by uuid;
ALTER TABLE documents ALTER COLUMN page_count DROP NOT NULL;        -- known after extraction
ALTER TABLE documents ALTER COLUMN extraction DROP NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS documents_ws ON documents (doc_name, workspace_id);

ALTER TABLE chunks ADD COLUMN IF NOT EXISTS workspace_id uuid NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001';
ALTER TABLE chunks ALTER COLUMN workspace_id SET DEFAULT current_workspace();
CREATE UNIQUE INDEX IF NOT EXISTS chunks_ws ON chunks (id, workspace_id);
CREATE INDEX IF NOT EXISTS chunks_ws_strategy_doc ON chunks (workspace_id, strategy, doc_name);

ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS workspace_id uuid NOT NULL
    DEFAULT '00000000-0000-0000-0000-000000000001';
ALTER TABLE embeddings ALTER COLUMN workspace_id SET DEFAULT current_workspace();

DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'chunks_doc_ws_fk') THEN
        ALTER TABLE chunks ADD CONSTRAINT chunks_doc_ws_fk FOREIGN KEY (doc_name, workspace_id)
            REFERENCES documents (doc_name, workspace_id) ON DELETE CASCADE;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'embeddings_chunk_ws_fk') THEN
        ALTER TABLE embeddings ADD CONSTRAINT embeddings_chunk_ws_fk FOREIGN KEY (chunk_id, workspace_id)
            REFERENCES chunks (id, workspace_id) ON DELETE CASCADE;
    END IF;
END $$;

-- Users belong to one workspace. Email is unique across all workspaces: login is by email,
-- before the workspace is known (see auth_user_by_email below).
CREATE TABLE IF NOT EXISTS users (
    id                    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id          uuid NOT NULL DEFAULT current_workspace() REFERENCES workspaces ON DELETE CASCADE,
    email                 text NOT NULL,
    password_hash         text NOT NULL,
    role                  text NOT NULL CHECK (role IN ('admin', 'member', 'viewer')),
    active                boolean NOT NULL DEFAULT true,
    must_change_password  boolean NOT NULL DEFAULT false,
    created_at            timestamptz NOT NULL DEFAULT now(),
    last_login_at         timestamptz,
    UNIQUE (id, workspace_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS users_email ON users (lower(email));

CREATE TABLE IF NOT EXISTS api_keys (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id  uuid NOT NULL DEFAULT current_workspace() REFERENCES workspaces ON DELETE CASCADE,
    name          text NOT NULL,
    prefix        text NOT NULL,                -- first characters, shown in lists
    key_hash      text NOT NULL UNIQUE,         -- SHA-256 of the key; the key itself is shown once
    role          text NOT NULL CHECK (role IN ('member', 'viewer')),
    created_by    uuid,
    created_at    timestamptz NOT NULL DEFAULT now(),
    last_used_at  timestamptz,
    revoked_at    timestamptz
);

CREATE TABLE IF NOT EXISTS conversations (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    workspace_id  uuid NOT NULL DEFAULT current_workspace() REFERENCES workspaces ON DELETE CASCADE,
    user_id       uuid,
    title         text,
    doc_names     text[],                       -- documents the user picked; NULL = automatic
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, workspace_id)
);

CREATE TABLE IF NOT EXISTS messages (
    id                  bigserial PRIMARY KEY,
    workspace_id        uuid NOT NULL DEFAULT current_workspace(),
    conversation_id     uuid NOT NULL,
    role                text NOT NULL CHECK (role IN ('user', 'assistant')),
    content             text NOT NULL,          -- the question, or the assistant's full reply
    search_query        text,                   -- the standalone question used for retrieval
    final_answer        text,
    not_found           boolean,
    sources             jsonb,                  -- the chunks given to the model: doc, page, chunk id
    citations           jsonb,                  -- cited (doc, page, cited text)
    flag                text,                   -- number-check warning, if any
    model               text,
    usage               jsonb,
    cost_usd            numeric(10, 6) NOT NULL DEFAULT 0,
    created_at          timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (conversation_id, workspace_id) REFERENCES conversations (id, workspace_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS messages_conversation ON messages (conversation_id, id);
CREATE INDEX IF NOT EXISTS messages_ws_day ON messages (workspace_id, created_at);

CREATE TABLE IF NOT EXISTS audit_log (
    id            bigserial PRIMARY KEY,
    workspace_id  uuid NOT NULL DEFAULT current_workspace(),
    at            timestamptz NOT NULL DEFAULT now(),
    actor         text,                         -- user id, "key:<id>", or "anonymous"
    action        text NOT NULL,                -- login, login_failed, upload, ask, ...
    detail        jsonb
);

-- Row-level security on every tenant table.
DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['documents', 'chunks', 'embeddings', 'users', 'api_keys',
                             'conversations', 'messages', 'audit_log'] LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('DROP POLICY IF EXISTS tenant ON %I', t);
        EXECUTE format('CREATE POLICY tenant ON %I USING (workspace_id = current_workspace())'
                       ' WITH CHECK (workspace_id = current_workspace())', t);
    END LOOP;
END $$;
ALTER TABLE workspaces ENABLE ROW LEVEL SECURITY;
ALTER TABLE workspaces FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS tenant ON workspaces;
CREATE POLICY tenant ON workspaces USING (id = current_workspace());

-- The two lookups that must happen before the workspace is known: sign-in by email and an
-- API key by its hash. SECURITY DEFINER runs them as the function owner (who bypasses RLS);
-- they return only the one matching row, and the app then sets app.workspace_id from it.
-- M5.3: name and brute-force lockout (5 wrong passwords lock the account for 15 minutes).
ALTER TABLE users ADD COLUMN IF NOT EXISTS name text;
ALTER TABLE users ADD COLUMN IF NOT EXISTS failed_logins int NOT NULL DEFAULT 0;
ALTER TABLE users ADD COLUMN IF NOT EXISTS locked_until timestamptz;

DROP FUNCTION IF EXISTS auth_user_by_email(text);   -- the returned columns changed in M5.3
CREATE FUNCTION auth_user_by_email(p_email text)
    RETURNS TABLE (id uuid, workspace_id uuid, email text, password_hash text, role text,
                   active boolean, failed_logins int, locked_until timestamptz)
    LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
    SELECT id, workspace_id, email, password_hash, role, active, failed_logins, locked_until
    FROM users WHERE lower(email) = lower(p_email) $$;

CREATE OR REPLACE FUNCTION auth_api_key(p_hash text)
    RETURNS TABLE (id uuid, workspace_id uuid, role text, revoked_at timestamptz)
    LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
    SELECT id, workspace_id, role, revoked_at FROM api_keys WHERE key_hash = p_hash $$;

-- M5.4: uploads. sha256 finds the same file uploaded twice in one workspace; quarter goes into
-- the chunk header of 10-Qs and earnings releases.
ALTER TABLE documents ADD COLUMN IF NOT EXISTS sha256 text;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS quarter int CHECK (quarter BETWEEN 1 AND 4);
CREATE UNIQUE INDEX IF NOT EXISTS documents_ws_sha256 ON documents (workspace_id, sha256) WHERE sha256 IS NOT NULL;

-- After a restart, the worker must find documents left queued or processing in *every*
-- workspace, before any request sets one: the only cross-workspace read the app needs.
CREATE OR REPLACE FUNCTION pending_documents()
    RETURNS TABLE (workspace_id uuid, doc_name text)
    LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public AS $$
    SELECT workspace_id, doc_name FROM documents WHERE status IN ('queued', 'processing') ORDER BY ingested_at $$;
