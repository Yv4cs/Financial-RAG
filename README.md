# finrag: chat with financial reports, with page citations

Work in progress (P2 of an AI back-office portfolio; P1: [DocExtraction](https://github.com/Yv4cs/DocExtraction)). Plan and status: [ROADMAP.md](ROADMAP.md). Numbers: [EXPERIMENTS.md](EXPERIMENTS.md).

```bash
uv sync
docker compose up -d db                     # Postgres + pgvector on 127.0.0.1:5433
uv run python scripts/download_data.py      # FinanceBench: 150 questions, 84 PDFs (free, ~160 MB)
uv run python scripts/ingest.py             # PDFs -> page text -> chunks (3 strategies) -> Postgres, ~3.5 min
uv run python scripts/chunk_stats.py        # what ingestion produced
uv run python scripts/compare_extraction.py # plain vs layout text extraction on 11 table rows
uv run python scripts/embed.py --model qwen3-0.6b --meta --strategies fixed   # chosen M3 index, ~26 min on the GPU
uv run python scripts/embed.py --strategies fixed                            # bge-small M2 baseline, ~1 min
uv run python scripts/eval_retrieval.py --pipelines vec-fixed vec-meta-qwen3 # recall@k / MRR on the dev questions
uv run python scripts/eval_retrieval.py --list                               # all pipelines measured in M2-M3
uv run python scripts/analyze_retrieval.py vec-fixed vec-meta-qwen3          # why: wrong-report hits, head to head
uv run python scripts/bench_models.py                                        # model size and CPU latency
uv run python scripts/answer_eval.py                                         # M4: cost estimate only (dry run)
uv run python scripts/answer_eval.py --yes                                   # M4: answer dev with Haiku 5.5 (~$0.07; key in .env)
uv run python scripts/score_answers.py dev_haiku-5-5_auto_k10_medium_v2 --yes  # correct / incorrect / refused (+ judge, ~$0.004)
uv run python scripts/check_judge.py                                         # judge vs hand labels
uv run python scripts/check_verifier.py dev_haiku-5-5_auto_k10_medium        # number check vs planted wrong numbers ($0)
uv run python scripts/create_workspace.py --name "Acme" --admin-email admin@acme.example   # M5: a workspace + its admin (asks for the password)
uv run uvicorn finrag.api:app --reload                                       # M5: the API, docs at http://localhost:8000/docs
uv run python scripts/injection_eval.py --runs 3                             # M6: prompt-injection check through the app (~$0.013)
uv run pytest                                # 92 tests; the tenancy and API tests need the database running
```

Database roles: the scripts above connect as the Postgres owner (`FINRAG_DB_URL`), which bypasses row-level security and puts its rows in the FinanceBench demo workspace. The web app (M5) connects as `finrag_app` (`FINRAG_APP_DB_URL`, password `FINRAG_APP_DB_PASSWORD`; both have local-only defaults), which row-level security confines to one workspace per request. `init_schema` (run by `ingest.py`) creates that role. Set `FINRAG_JWT_SECRET` (32+ characters) or every restart signs everyone out. Uploaded PDFs go to `FINRAG_STORAGE_DIR` (default `data/app/storage`, gitignored), one folder per workspace.

## Run the app locally

After the setup above (database, the 84 reports ingested and embedded with Qwen3, `ANTHROPIC_API_KEY` in `.env`):

```bash
uv run python scripts/create_user.py --email you@example.com --role viewer      # a sign-in for the FinanceBench demo workspace (asks for a password)
uv run python scripts/create_workspace.py --name "Acme" --admin-email admin@acme.example   # or: your own workspace, to upload your reports
uv run uvicorn finrag.api:app --port 8000
```

Open http://localhost:8000 and sign in. The page lists the workspace's documents (members and admins of a non-demo workspace can upload a PDF with its company, form and fiscal year; it is searchable when its status disappears, about 20 s for a 10-K on a GPU). Ask a question: the status line shows the search, the answer streams in, then the final answer, the cited pages (click one to open the PDF at that page), a warning when a number in the answer could not be found in the cited text, and the cost. Follow-up questions ("And in FY2018?") are rewritten into a standalone question, shown as "Searched for: …". API docs: http://localhost:8000/docs.

Each answer costs about $0.0013 (Claude Haiku 5.5); each workspace has a daily budget (default $1), shown at the top right. Rate limits (questions 10/min per user and 30/min per workspace, uploads 30/hour, sign-ins 20 per 5 min per address) can be changed with `FINRAG_RATE_ASK_PER_USER` and the like (see `finrag/api.py`); behind a reverse proxy set `FINRAG_TRUSTED_PROXY=1`. The embedding model loads in the background at start-up (~2.3 GB; set `FINRAG_PRELOAD_MODEL=0` to load it on the first question instead).

## Use it from another app

`POST /ask` with an `X-API-Key` header returns the answer, its citations (document, 1-based page, quoted text) and the cost as one JSON response; `conversation_id` continues a conversation. Request, response, errors and code in Python and JavaScript: [`examples/`](examples/README.md).

The client-facing README (diagrams, results, cost) is written at milestone M8.
