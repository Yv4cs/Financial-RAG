# P2 roadmap: chat with financial reports, with page citations (RAG)

> Status: M0 done, M1 next · started 2026-12-04
> Each milestone ends with numbers in `EXPERIMENTS.md` and self-check questions the owner answers without notes.

## Business problem (for the case study)

Analysts, accountants and finance teams spend hours searching 100–300 page reports (10-K, 10-Q, earnings releases) for one number or one policy. Generic chatbots answer confidently and wrongly: in the FinanceBench paper, GPT-4-Turbo with a shared retrieval index answered or refused **81%** of the 150 open questions incorrectly.

**Product:** upload a company's reports, ask in plain English, get an answer **with the page it came from**, and an honest "not found in these documents" when the answer is not there.

**Upwork jobs this proves:** "RAG chatbot over company docs", "AI assistant for our knowledge base", "Integrate an LLM into our SaaS".

**Promise to measure** (case-study sentence, numbers filled in at the end):
*"Answers X% of FinanceBench questions correctly with a cited page, says 'not found' instead of guessing Y% of the time, at $Z per question."*

## Data

| Source | What | Use |
|---|---|---|
| [FinanceBench](https://github.com/patronus-ai/financebench) open sample | 150 questions, answers, justification, **evidence page numbers**; 84 PDFs from 32 US companies (64 10-K, 8 10-Q, 6 8-K, 6 earnings), 166 MB | Corpus + eval set |
| Question types | 50 metrics-generated, 50 domain-relevant, 50 novel-generated | Stratify the split |

- Evidence page numbers make **retrieval measurable for $0**: is the evidence page in the top-k results? No LLM needed.
- License: the Hugging Face card says **CC BY-NC 4.0** (non-commercial). A portfolio demo is fine; a client project uses the client's own documents.
- Split (fixed seed, stratified by question type): **dev 50 / test 100**. Every design choice is made on dev; test runs once at the end (same rule as P1).

## Architecture (target)

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (once per document, $0)"]
        PDF["PDF"] --> PAGES["Pages → text<br/>(tables kept)"] --> CHUNK["Chunks + metadata<br/>company · year · page"] --> EMB["Local embeddings<br/>(GPU)"]
    end
    EMB --> DB[("Postgres<br/>pgvector + full-text")]
    Q["Question"] --> RET["Hybrid search<br/>vector + keyword"] --> RR["Rerank"] --> LLM["Claude<br/>search_result blocks<br/>→ answer + page citations"]
    DB --> RET
    LLM --> A["Answer · cited pages ·<br/>or 'not found'"]
```

## Key decisions (to be confirmed by measurement)

| Decision | Starting choice | Why | Measured in |
|---|---|---|---|
| Vector store | **Postgres + pgvector** (Docker) | One database for vectors, keyword search, users and tenants; what most clients already run; free | M0 |
| Embeddings | **Local open models** on the RTX 5060 Ti | $0 per run, data never leaves the machine (a selling point). Candidates: `bge-small-en-v1.5` (tiny, fits a free host), `Qwen3-Embedding-0.6B`, `BGE-M3` | M3 |
| Keyword search | Postgres full-text (`tsvector`) | Exact terms like "PP&E", "EBITDA", ticker symbols are where vectors miss | M3 |
| Fusion | Reciprocal Rank Fusion | No score calibration needed between vector and keyword | M3 |
| Reranker | Local cross-encoder (e.g. `bge-reranker-v2-m3`) | Usually the largest single gain; $0 locally | M3 |
| Context for chunks | First **free metadata headers** (company, form, period, section); LLM "contextual retrieval" only if dev shows it pays | Full contextual retrieval over 84 long PDFs ≈ $10, more than the remaining budget | M3 |
| Answering | Claude, retrieved chunks as **`search_result` content blocks** with citations | Native page-level citations instead of asking the model to write "[p. 59]" itself | M4 |
| Dev model / final model | Haiku for every dev run; Sonnet or Opus once on test | Cost (see budget) | M4 |
| Auth, roles, audit, Docker | **Reused from P1** | Already built and tested | M5 |

## Budget (Claude API)

| Step | Estimate |
|---|---|
| M0–M3: ingestion, embeddings, retrieval eval | **$0** (local) |
| M4: one dev answer run, Haiku, 50 questions | ≈ $0.10 |
| M4: LLM judge on dev answers, Haiku | ≈ $0.05 per run |
| M4: final test run, 100 questions | Sonnet ≈ $2–3 · Opus ≈ $5 |
| Optional: LLM contextual retrieval | ≈ $10 for all 84 docs: only on a dev subset first |
| **Total planned** | **≈ $3–6** → top up the account before M4 |

Every paid run prints its estimate before starting and saves raw outputs so re-scoring is free.

## Milestones

### M0: Setup and data ($0) ✅
- [x] FinanceBench metadata downloaded; 84 used documents identified.
- [x] `uv` project, `docker compose` with Postgres 17 + pgvector 0.8.
- [x] `scripts/download_data.py`: only the 84 PDFs the questions use (159 MB), each checked against the upstream git hash.
- [x] `scripts/make_split.py`: dev 50 (38 documents) / test 100 (61 documents), stratified, seed fixed, committed in `eval/split.json`.

**Self-check**
- [ ] Why only 84 of 368 PDFs, and what would change with all 368 in one index?
- [ ] Why is the test split written to disk once instead of recomputed?

### M1: Ingestion ($0)
- [ ] PDF → text per page (keep the page number on every chunk; it is the citation).
- [ ] Tables: compare plain text extraction vs a layout-aware extractor on 10 statement pages.
- [ ] Chunking strategies: per page · fixed 512 tokens with overlap · by section heading.
- [ ] Store chunks + metadata (company, doc, form type, fiscal period, page) in Postgres.

**Self-check**
- [ ] Why does a cash-flow table break naive chunking, and how do you see it?
- [ ] What is chunk overlap for, and what does it cost?

### M2: Retrieval eval and baseline ($0)
- [ ] Metric: **evidence-page recall@k** (k = 5, 10, 20) and MRR, per question type.
- [ ] Two settings, like the FinanceBench paper: *single document* (the user chose the report) and *shared index* (search all 84).
- [ ] Baseline: vector search only, `bge-small`, per-page chunks.

**Self-check**
- [ ] Why measure retrieval separately from answers?
- [ ] Recall@5 vs MRR: what does each tell you?

### M3: Better retrieval ($0)
- [ ] Embedding model comparison (3 local models): recall, index time, RAM for query-time embedding.
- [ ] Hybrid search (vector + full-text, RRF).
- [ ] Reranker on the top 50.
- [ ] Metadata filters from the question (company, year) vs free search.
- [ ] Metadata headers on chunks; LLM contextual retrieval only on a dev subset if cheap enough.

**Self-check**
- [ ] When does keyword search beat embeddings? Give two FinanceBench examples.
- [ ] Why rerank only the top 50 instead of the whole corpus?

### M4: Answers with citations (paid, small)
- [ ] Claude with `search_result` blocks; answers cite chunk → page.
- [ ] "Not found" behaviour: the model must refuse when retrieval missed, never guess.
- [ ] Scoring: correct / incorrect / refused (FinanceBench categories); numbers compared with tolerance; LLM judge for text answers, **checked against 20 hand-labelled answers** before trusting it.
- [ ] Prompt caching for the fixed system prompt.
- [ ] Dev with Haiku; final test run once (Sonnet or Opus).

**Self-check**
- [ ] Why is a wrong answer worse than "not found" for a finance client?
- [ ] How do you know the LLM judge itself is right?

### M5: Chat product
- [ ] FastAPI: upload documents (background ingestion), ask, **streaming** answers (SSE), conversation history with question rewriting for follow-ups ("and in 2019?").
- [ ] Auth, roles, audit, budget cap reused from P1.
- [ ] **Multi-tenancy:** every row has a workspace id; Postgres row-level security; a test proves tenant A never sees tenant B's chunks.
- [ ] Chat UI with clickable citations that open the PDF page.

### M6: Security
- [ ] Prompt-injection tests: a document containing "ignore previous instructions…" must not change behaviour or leak other documents.
- [ ] Document text is always passed as data (search results), never as instructions.
- [ ] Rate limit and daily budget per workspace.

**Self-check**
- [ ] Direct vs indirect prompt injection; which one is the RAG risk?

### M7: Integration ("add AI to our SaaS")
- [ ] Public API with API keys: `POST /ask` returning answer + citations as JSON; OpenAPI docs.
- [ ] Small example: calling it from another app (curl, Python, JavaScript fetch).

### M8: Deploy and portfolio
- [ ] Free deploy: app on Render free, Postgres with pgvector on a free managed tier (Neon or Supabase); query-time embedding model must fit the free host (decided by M3 numbers).
- [ ] README for clients: diagrams, eval table, cost per question, limitations (same style as P1).
- [ ] 2-minute video and case-study sentence.
- [x] Separate GitHub repo: https://github.com/Yv4cs/Financial-RAG

## Definition of done for P2
- [ ] Retrieval and answer numbers on the 100-question test set, run once.
- [ ] Every answer shows the page it came from; "not found" is measured, not assumed.
- [ ] Tenant isolation and prompt-injection tests pass.
- [ ] Live demo URL.
- [ ] The owner can explain every design choice in a client interview.

**After P2: start sending Upwork proposals** (see `../PLAN.md`).
