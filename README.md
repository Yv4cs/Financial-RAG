# finrag: chat with financial reports, with page citations

Work in progress (P2 of an AI back-office portfolio; P1: [DocExtraction](https://github.com/Yv4cs/DocExtraction)). Plan and status: [ROADMAP.md](ROADMAP.md). Numbers: [EXPERIMENTS.md](EXPERIMENTS.md).

```bash
uv sync
docker compose up -d db                     # Postgres + pgvector on 127.0.0.1:5433
uv run python scripts/download_data.py      # FinanceBench: 150 questions, 84 PDFs (free, ~160 MB)
```

The client-facing README (diagrams, results, cost) is written at milestone M8.
