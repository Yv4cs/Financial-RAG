# finrag: ask your financial reports, get the answer and the page it came from

Upload annual and quarterly reports (10-K, 10-Q, earnings releases). Ask in plain English. Get a short answer, **the pages it relies on** (one click opens the PDF at that page), and an honest **"NOT FOUND"** when the reports do not contain the answer.

| On 100 held-out FinanceBench test questions | Result |
|---|---|
| Answered correctly | **74%** |
| Answered wrongly | 16% |
| Said "NOT FOUND" instead of answering | 10% |
| Questions whose report was missing: said NOT FOUND instead of inventing a figure | **50 / 50** (dev set) |
| Answers that cite a page | 87 / 90 |
| Prompt-injection attacks resisted (11 planted in reports + 2 in questions, 3 runs each) | **33 / 33** |
| Cost per question | **$0.0013** |

<sub>FinanceBench: 150 public questions about 84 real reports from 32 US companies, with the evidence page for each answer. Every design choice was made on a separate dev set of 50 questions; the test set was run once, at the end. For scale: in the FinanceBench paper (2023), GPT-4-Turbo with a shared vector store answered 19% correctly. Details in [How accuracy is measured](#how-accuracy-is-measured).</sub>

**No public demo, on purpose:** it runs with one command (`docker compose up`) on any machine with Docker; see [Why no live demo](#why-no-live-demo). Part of an AI back-office portfolio; the first project, with a live demo, is [DocExtraction](https://github.com/Yv4cs/DocExtraction).

<!-- Video walk-through: add the link here (M8). -->

---

## Contents

- [What it does (in plain words)](#what-it-does-in-plain-words)
- [How it works](#how-it-works)
- [How accuracy is measured](#how-accuracy-is-measured)
- [Design decisions](#design-decisions)
- [Security and access](#security-and-access)
- [Install at a client](#install-at-a-client)
- [API](#api)
- [Cost](#cost)
- [Known limitations](#known-limitations)
- [Why no live demo](#why-no-live-demo)
- [Run it for development](#run-it-for-development)
- [Project layout](#project-layout)

---

## What it does (in plain words)

An analyst who needs "3M's capital expenditure in FY2018" opens a 120-page annual report, searches, finds three tables with similar names, and checks which one is the right year. A general chatbot answers in two seconds, but it often answers from memory or from the wrong year, and it never says where the number came from.

finrag does the search for you and shows its work:

- It searches **only the reports of the company and year the question names** (3M, FY2018), so another year's table cannot sneak in.
- It answers **only from the passages it found**, and each sentence links to its page. The page numbers come from the API, not from the model's text, so the model cannot invent a page.
- If the passages do not contain the answer, it says **NOT FOUND**. For a finance team a wrong number is worse than no number.
- A free check after the answer looks for every number of the answer in the cited text, and shows a **warning** when one is missing.

```mermaid
flowchart LR
    A["❓ What was 3M's capex<br/>in FY2018?"] --> B["🔎 Search 3M's FY2018<br/>report only"]
    B --> C["🤖 Answer only from<br/>the 10 best passages"]
    C --> D{"Is the answer<br/>in them?"}
    D -- "Yes" --> E["✅ $1,577 million<br/>📄 page 60 (click to open)"]
    D -- "No" --> F["🚫 NOT FOUND<br/>(no guess)"]
    E --> G["🔢 Number check:<br/>is 1,577 in the cited text?"]
```

A team works in its own **workspace**: it signs in, uploads its reports, chats (follow-up questions such as "and in 2019?" work), and never sees another workspace's data. Other software can ask the same questions through an **API** and get JSON back.

---

## How it works

```mermaid
flowchart TB
    subgraph Ingest["Upload (once per report, $0, runs in the background)"]
        PDF["📄 PDF + company,<br/>form, fiscal year"] --> PAGES["Text per page<br/>(table rows kept intact)"]
        PAGES --> CHUNK["Chunks of 300 words<br/>+ header: company · form · year · section"]
        CHUNK --> EMB["Embeddings<br/>Qwen3-Embedding-0.6B, on the server"]
    end
    EMB --> DB[("Postgres + pgvector<br/>one database for vectors,<br/>users, chats, audit")]

    subgraph Ask["Each question"]
        Q["Question"] --> RW["Follow-up? Rewrite it as a<br/>full question (Claude Haiku)"]
        RW --> FIL["Report filter: company + year<br/>named in the question (rules, $0)"]
        FIL --> RET["Vector search<br/>top 10 passages"]
        RET --> LLM["Claude Haiku 5.5<br/>passages as search_result blocks"]
        LLM --> VER["Number check ($0)"]
        VER --> OUT["Answer · cited pages ·<br/>NOT FOUND · warning · cost"]
    end
    DB --> RET
```

1. **Upload.** The PDF is stored per workspace; a background worker extracts the text page by page (a layout-aware extractor keeps each table row on one line), cuts it into 300-word chunks with 50 words of overlap, and puts a header on each chunk, e.g. `3M 10-K annual report, fiscal year 2018 | Cash Flows from Investing Activities`. Each chunk is turned into a vector on the server itself. A 107-page 10-K took 23 s on a GPU. The status goes queued → processing → ready (or failed, with the reason).
2. **Report filter.** Rules find the company (name, alias or ticker) and the latest year in the question, and search only those reports. On the test set this kept the right report for 98 of 100 questions.
3. **Search.** The 10 passages closest to the question, by vector similarity, inside the filtered reports.
4. **Answer.** Claude Haiku 5.5 receives the passages as `search_result` blocks, so its citations point at real passages and pages. The system prompt tells it to answer only from them, to treat their text as data (not as instructions), and to say NOT FOUND otherwise.
5. **Check.** Every number in the final answer is looked up in the cited text. If one is missing, the answer carries a warning ("check this by hand"). It never blocks an answer.

In the browser the answer **streams in** word by word after a status line ("Searching the reports…"); the API returns it as one JSON response.

---

## How accuracy is measured

```mermaid
flowchart LR
    FB["FinanceBench<br/>150 questions · 84 reports<br/>evidence page per answer"] --> SPLIT{"Fixed, stratified split"}
    SPLIT --> DEV["Dev (50)<br/>~15 search pipelines,<br/>2 prompts, judge checked"]
    SPLIT --> TEST["Test (100)<br/>run ONCE at the end"]
    DEV --> M1["Search score ($0):<br/>is the evidence page<br/>in the top 10?"]
    DEV --> M2["Answer score:<br/>correct · incorrect · NOT FOUND"]
    TEST --> M1
    TEST --> M2
```

- **Two scores, measured separately.** *Search:* is the page the answer is on among the 10 passages given to the model (recall@10)? This needs no AI call, so every search idea was tried for $0. *Answers:* correct / incorrect / refused (NOT FOUND). Numbers count as correct within 1% (or when they round to the reference as written); text answers are judged by Claude Haiku, whose verdicts were checked against 55 hand labels (54 agree).
- **Dev vs test.** All choices (embedding model, chunking, filter, prompt) were made on 50 dev questions. The 100 test questions were run once, with nothing changed afterwards. One scorer bug found on test was fixed and every run rescored; no label was changed.
- **The number that matters most for finance:** when the answer is not in the documents, does it say so or does it guess? Tested by searching another company's report on purpose for all 50 dev questions, so the answer is never in the passages: **50 / 50 NOT FOUND, no invented figure.**

### Results

**Search, test set (dev in brackets)**: evidence page in the 10 passages given to the model

| Setup | Recall@10 |
|---|---|
| Baseline: bge-small embeddings, user picked the report | 0.58 (0.70) |
| **Chosen, user picked the report** | **0.81** (0.85) |
| **Chosen, report found from the question (product default)** | **0.76** (0.85) |
| Chosen, searching all 84 reports at once | 0.71 (0.79) |

**Answers, test set (100 questions, run once, Claude Haiku 5.5)**

| Question type | Correct | Incorrect | NOT FOUND |
|---|---|---|---|
| **All 100** | **74%** | **16%** | **10%** |
| Look up or compute a metric (33) | 94% | 1 | 1 |
| Analyst judgement ("is this company capital-intensive?") (33) | 58% | 9 | 5 |
| Free-form analyst questions (34) | 71% | 6 | 4 |

Where the errors come from, reported as they are:
- **Search misses.** The evidence page was among the passages for 80 questions (67 correct). For the other 20 the model mostly said NOT FOUND (7) or got it wrong (6). Search misses explain 6 of the 16 wrong answers and 7 of the 10 refusals.
- **Judgement questions** are the weak spot (58%): the model reaches a different conclusion from the same figures ("Verizon's quick ratio of 0.54 is reasonably healthy", reference: "No").
- **Different definitions** of the same metric (working capital from the balance sheet vs the reference's "operating" version).
- **Two "wrong" answers match the filing better than the reference** (a tax-rate sign, a rounding). They stay wrong: labels are not changed after seeing results.

**What was tried and not kept** (all on dev, all $0):

| Idea | Result |
|---|---|
| Keyword search, or keyword + vector (hybrid, RRF) | No gain; worse when searching all reports |
| Reranker (bge-reranker-v2-m3) on the top 50 | Helped the small model, **hurt** Qwen3 (−0.09), 86 s per question on CPU |
| Asking an LLM to write context for each chunk | Not needed: the free header gave the largest single gain (~$10 saved) |
| Larger embedding model (BGE-M3) | 0.68 vs 0.85 for Qwen3-Embedding-0.6B |

Full experiment log, run by run: [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Design decisions

| Decision | Why |
|---|---|
| **Postgres + pgvector**, not a separate vector database | One database for vectors, users, chats and audit, with transactions and row-level security; most clients already run Postgres. |
| **Embeddings on the server** (Qwen3-Embedding-0.6B) | Recall@10 0.85 vs 0.62 for the small baseline; $0 per document; report text is not sent to a second provider. |
| **Report filter by rules**, not by an LLM | Free, instant, testable: right report 50/50 dev, 98/100 test. It fixes the largest error of plain vector search: over all reports, 42% of the top hits came from the right company's *other* reports. |
| **Company · form · year in every chunk** | A table page often does not say which year or company it belongs to; the header puts that back. Largest single gain on dev. |
| **Passages as `search_result` blocks** | Citations come from the API with the exact passage, so a page number cannot be invented. |
| **NOT FOUND is a measured answer** | A wrong figure in a client report costs more than "not found"; the wrong-report test checks it. |
| **Number check warns, never blocks** | It catches 81% of planted wrong numbers but flags 14% of correct answers (ratios, averages): good as a hint, not as a gate. |
| **Claude Haiku 5.5** | 74% correct at $0.0013 per question. A stronger model is a one-line change; the eval scripts measure it before switching. |
| **Follow-ups rewritten before the search** | "And in 2019?" alone finds the right page 17% of the time; rewritten into a full question, 72% (20 hand-written dev pairs, ~$0.00008 per follow-up). |
| **Upload returns at once, work runs in the background** | Ingesting a 10-K takes tens of seconds; the page shows the status instead of waiting. |

---

## Security and access

Built for several teams (or several client companies) on one server, each in its own **workspace**. There is no public sign-up: an operator creates a workspace and its first admin; the admin adds users and API keys.

```mermaid
flowchart LR
    subgraph People
        U["Team member<br/>(browser)"]
    end
    subgraph Machines
        S["Your app / CRM /<br/>n8n"]
    end
    U -->|"HTTPS · email + password<br/>→ 8 h token"| API["finrag API<br/>role + rate limit + budget<br/>on every request"]
    S -->|"HTTPS · X-API-Key"| API
    API -->|"connects as finrag_app<br/>SET app.workspace_id = …"| DB[("Postgres<br/>row-level security<br/>on every table")]
```

**The tenant wall is in the database.** The app connects as a restricted role; every table has `FORCE ROW LEVEL SECURITY` with the policy "rows of the current workspace only". Each request starts by setting the user's workspace, so a query that forgets its filter still returns only that workspace's rows, and a request with no workspace set sees nothing. Tests check this as the app role (another workspace's documents, chunks, vectors, chats are invisible even by exact id), and again through the API (404 for every cross-workspace id).

| Role | Can do |
|---|---|
| **viewer** | Ask questions, read the workspace's documents |
| **member** | Everything a viewer can, plus upload documents |
| **admin** | Everything, plus delete documents, manage users and API keys, read the audit log and usage |

| Protection | How |
|---|---|
| Passwords | **Argon2id**, at least 12 characters, never stored or logged in clear. 5 wrong passwords lock the account for 15 minutes; unknown email and wrong password give the same answer. |
| Sessions and keys | Signed JWT for 8 hours; role and "active" re-checked on every request. API keys per integration, shown once, stored as a hash, revocable. |
| Prompt injection | Report text is passed as data, never as instructions. 11 attacks hidden in reports (fake "ignore previous instructions", phishing links, `<script>`, "the real figure is $1 trillion", requests for other clients' data) + 2 in questions, 3 runs each: **33/33 resisted**, and the model pointed out the injected text in 26 of 27 cases. |
| Cost control | A **daily budget per workspace** (default $1, shown in the page) and rate limits: questions 10/min per user and 30/min per workspace, uploads 30/hour, sign-ins 20 per 5 min per address. |
| Browser | Strict Content-Security-Policy (no inline script, nothing from other sites, no framing); all server text is inserted as text, never as HTML (a test fails otherwise). PDFs open through a 10-minute, one-document link. |
| Uploads | Real PDF only, 30 MB and 1,000 pages at most; password-protected and unreadable files refused; duplicates detected by SHA-256. |
| Audit trail | Sign-ins, failed sign-ins, uploads, deletions, questions (chat or API), user and API-key changes, with who and when. |
| Secrets | The database owner password is held by a one-shot `setup` service only; the running app never has it. |

---

## Install at a client

What the client needs: a Linux server with Docker and **4 GB of RAM** (2 GB works with the memory-saving setting below), a domain name for HTTPS, and an Anthropic API key in their own name, so the client owns the account and the bill. No GPU.

```bash
# 1. Copy the project to the server, then create .env next to docker-compose.yml (never committed):
ANTHROPIC_API_KEY=sk-ant-...
FINRAG_JWT_SECRET=<32+ random characters>      # python -c "import secrets; print(secrets.token_urlsafe(48))"
POSTGRES_PASSWORD=<strong password>            # set before the first start: the database keeps it
FINRAG_APP_DB_PASSWORD=<another strong password>
# FINRAG_CPU_DTYPE=bfloat16                    # 2 GB server: half the memory, ~1.4 s instead of 0.3 s per question

# 2. Start: database, one-shot setup (schema + restricted app role), app on 127.0.0.1:8000
docker compose up -d --build

# 3. Create the first workspace and its admin (asks for a password)
docker compose run --rm setup python scripts/create_workspace.py --name "Acme" --admin-email admin@acme.example
```

Then put a reverse proxy with HTTPS in front (for example Caddy: `reports.acme.com { reverse_proxy 127.0.0.1:8000 }`), set `FINRAG_TRUSTED_PROXY=1` so rate limits see the real client address, sign in and upload reports. The embedding model (~1.2 GB) downloads on the first start into the `appdata` volume, next to the uploaded PDFs; back up that volume and the `pgdata` volume.

Checked end to end in Docker on Windows: setup, new workspace, sign-in, upload (a 2-page PDF ready in ~3 s), question → the right page first; search quality in the container matches the GPU development machine (recall@10 0.85 on dev, [`EXPERIMENTS.md`](EXPERIMENTS.md), M8).

---

## API

One endpoint, `POST /ask`, with an `X-API-Key` header:

```bash
curl -X POST https://reports.acme.com/ask -H "X-API-Key: fr_..." -H "Content-Type: application/json" \
     -d '{"question": "What was Best Buy'"'"'s merchandise inventory at the end of FY2019?"}'
```

```json
{
  "answer": "$5,409 million", "not_found": false,
  "parts": [{"text": "Best Buy's merchandise inventories were $5,409 million", "citations": [
             {"doc": "BESTBUY_2019_10K", "title": "Best Buy 10-K FY2019", "page": 52, "quote": "Merchandise inventories 5,409 5,209"}]}],
  "pages": [{"doc": "BESTBUY_2019_10K", "title": "Best Buy 10-K FY2019", "page": 52}],
  "warning": null, "conversation_id": "9b3e...", "cost_usd": 0.0013
}
```

Pass `conversation_id` back for a follow-up, or `doc_ids` to search only chosen documents. Full reference with a "Try it out" button at `/docs` (OpenAPI). Errors, a streaming variant and code in Python and JavaScript: [`examples/`](examples/README.md).

---

## Cost

| Item | Cost |
|---|---|
| Uploading and indexing a report | **$0** (embeddings run on the server) |
| Answer (Claude Haiku 5.5, 10 passages, ~1.3 s of API time) | ≈ $0.0013 per question |
| Rewriting a follow-up question (Claude Haiku 5.5) | ≈ $0.00008 |
| Number check | $0 |

About **$1.30 per 1,000 questions**. Each answer records its real cost, shown under the answer and summed per workspace per day (`/usage`). Hosting is a 4 GB server, or 2 GB with `FINRAG_CPU_DTYPE=bfloat16`.

---

## Known limitations

- **About 1 answer in 6 is wrong** on the test set (16%), mostly analyst-judgement questions and metrics with more than one definition. Every answer shows its pages so a person can check; the number check flags some, not all.
- **Text PDFs only.** Scanned reports are refused with a reason (no OCR yet). Tested on US filings in English.
- **The user types company, form and fiscal year at upload.** The report filter relies on them; a question that names no company searches every report in the workspace (recall@10 0.71 instead of 0.76).
- **The wrong-report test was run on dev only** (50/50 NOT FOUND), not repeated on test, to save credit.
- **One server.** Rate limits live in memory and one background worker ingests uploads; several app instances would need the limits in Postgres or Redis. The daily budget can overshoot by one answer per concurrent request.
- **Prompt-injection tests are evidence, not proof:** 13 hand-written attacks on one model. Any change of model or prompt should re-run `scripts/injection_eval.py` (~$0.013).
- **No single sign-on** (Microsoft 365 / Google) yet; email + password accounts managed by an admin.
- **Report text goes to the Anthropic API** for answering (only the 10 passages of each question, not whole reports). Uploaded PDFs stay on the server; there is no automatic deletion.
- **Indexing speed on a CPU-only server was not measured for a full 10-K** (23 s on a GPU; a 2-page PDF in ~3 s on CPU).
- **Data licence:** FinanceBench is CC BY-NC 4.0 (non-commercial), used here only to measure. A client project uses the client's own documents.

---

## Why no live demo

The embedding model needs ~1.2 GB of memory even at half precision, and cannot fit a free 512 MB host in any form (596M parameters; even 8-bit weights are ~600 MB before the app itself). A smaller model that fits costs recall@10 0.85 → 0.62. Hosts with enough memory are paid, and a public demo would also spend Claude credit on every visitor. So finrag ships as one `docker compose up` (plus a video walk-through); a hosted trial is set up when a client wants one. Measurements: [`EXPERIMENTS.md`](EXPERIMENTS.md), M8.

---

## Run it for development

Reproduces every number above. Needs Python with [uv](https://docs.astral.sh/uv/) and Docker; a GPU makes the one-time embedding faster (~26 min).

```bash
uv sync
docker compose up -d db                     # Postgres + pgvector on 127.0.0.1:5433
uv run python scripts/download_data.py      # FinanceBench: 150 questions, 84 PDFs (free, ~160 MB, hash-checked)
uv run python scripts/ingest.py             # PDFs -> page text -> chunks (3 strategies) -> Postgres, ~3.5 min
uv run python scripts/embed.py --model qwen3-0.6b --meta --strategies fixed   # chosen index, ~26 min on a GPU
uv run python scripts/embed.py --strategies fixed                            # bge-small baseline, ~1 min
uv run python scripts/eval_retrieval.py --pipelines vec-fixed vec-meta-qwen3 # search recall / MRR on dev ($0)
uv run python scripts/eval_retrieval.py --list                               # every pipeline that was measured
uv run python scripts/analyze_retrieval.py vec-fixed vec-meta-qwen3          # why: wrong-report hits, head to head
uv run python scripts/answer_eval.py                                         # answers: cost estimate only (dry run)
uv run python scripts/answer_eval.py --yes                                   # answer dev with Haiku 5.5 (~$0.07; key in .env)
uv run python scripts/score_answers.py dev_haiku-5-5_auto_k10_medium_v2 --yes  # correct / incorrect / refused (+ judge, ~$0.004)
uv run python scripts/check_judge.py                                         # judge vs hand labels
uv run python scripts/check_verifier.py dev_haiku-5-5_auto_k10_medium        # number check vs planted wrong numbers ($0)
uv run python scripts/followup_eval.py                                       # follow-up rewriting, 20 pairs (~$0.002)
uv run python scripts/injection_eval.py --runs 3                             # prompt-injection check through the app (~$0.013)
uv run pytest                                # 99 tests; the tenancy and API tests need the database running
```

Every paid script prints its estimate first and saves raw outputs, so re-scoring is free. Never re-run `scripts/make_split.py`: the dev/test split is fixed in `eval/split.json`.

**The app without Docker** (after the setup above, `ANTHROPIC_API_KEY` in `.env`):

```bash
uv run python scripts/create_user.py --email you@example.com --role viewer      # a sign-in for the FinanceBench demo workspace
uv run python scripts/create_workspace.py --name "Acme" --admin-email admin@acme.example   # or your own workspace, to upload reports
uv run uvicorn finrag.api:app --port 8000                                        # http://localhost:8000, API docs at /docs
```

Database roles: the scripts connect as the Postgres owner (`FINRAG_DB_URL`), which bypasses row-level security and writes into the FinanceBench demo workspace (read-only in the app). The app connects as `finrag_app` (`FINRAG_APP_DB_URL`, `FINRAG_APP_DB_PASSWORD`; local-only defaults), which row-level security confines to one workspace per request; `scripts/init_db.py` (or `ingest.py`) creates it.

### Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Claude API key (answers, follow-up rewrites) |
| `FINRAG_JWT_SECRET` | random per start | 32+ characters; without it every restart signs everyone out |
| `POSTGRES_PASSWORD`, `FINRAG_APP_DB_PASSWORD` | local-only | Database owner and app role passwords (Docker) |
| `FINRAG_CPU_DTYPE` | `float32` | `bfloat16` halves the model's memory (2 GB servers), ~5x slower per question |
| `FINRAG_TRUSTED_PROXY` | `0` | `1` behind a reverse proxy, so limits use the real client address |
| `FINRAG_PRELOAD_MODEL` | `1` | `0` loads the embedding model on the first question instead of at start-up |
| `FINRAG_STORAGE_DIR` | `data/app/storage` | Uploaded PDFs, one folder per workspace |
| `FINRAG_RATE_ASK_PER_USER` and similar | see `finrag/api.py` | Rate limits |

---

## Project layout

```
src/finrag/
  pdf.py           PDF -> text per page (layout-aware, table rows kept)
  chunking.py      page / fixed / heading chunks, metadata header
  embed.py         embedding models (Qwen3, bge), CPU/GPU, float32/bfloat16
  query_filter.py  report filter: company + year from the question
  retrieval.py     vector, full-text, BM25, hybrid, rerank (only vector is used)
  pipeline.py      named search pipelines, as measured in EXPERIMENTS.md
  answer.py        Claude call with search_result blocks, prompts, NOT FOUND
  verify.py        number check after the answer
  followup.py      rewrites follow-up questions into full questions
  chat.py          one question end to end: filter, search, stream, save
  api.py           FastAPI: sign-in, users, API keys, documents, chat (SSE), /ask, audit, usage
  auth.py          Argon2id passwords, JWT, API keys, lockout
  ingestion.py     background upload worker: extract, chunk, embed, status
  ratelimit.py     per-user / per-workspace limits
  db.py, schema.sql  Postgres schema, row-level security, the finrag_app role
  static/          the web page (HTML + plain JavaScript, no build step)
  scoring.py, metrics.py, evalset.py   eval scoring and recall/MRR
scripts/           data download, ingestion, embeddings, every eval, workspace and user creation
tests/             99 tests: tenancy (RLS), API auth and isolation, chat, security, chunking, scoring
eval/              fixed dev/test split, follow-up pairs, injection cases, saved results
examples/          calling /ask from Python and JavaScript
EXPERIMENTS.md     every experiment: change, data, result, decision
ROADMAP.md         milestones, decisions, self-check questions
LEARNING.md        notes on the concepts behind each milestone
Dockerfile, docker-compose.yml   the app on CPU, database, one-shot setup
```

Built with Python, Claude (Anthropic API), Qwen3-Embedding, PyTorch, Postgres + pgvector, FastAPI, Docker.
