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
uv run python scripts/score_answers.py dev_haiku-5-5_auto_k10_medium --yes  # correct / incorrect / refused (+ judge, ~$0.004)
uv run python scripts/check_judge.py                                         # judge vs hand labels
uv run python scripts/check_verifier.py dev_haiku-5-5_auto_k10_medium        # number check vs planted wrong numbers ($0)
uv run pytest
```

The client-facing README (diagrams, results, cost) is written at milestone M8.
