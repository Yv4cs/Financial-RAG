"""Retrieval eval: is the FinanceBench evidence page among the chunks we retrieve? $0, no LLM.

    uv run python scripts/eval_retrieval.py                               # M2 baseline (vec-fixed), dev
    uv run python scripts/eval_retrieval.py --pipelines vec-fixed vec-meta --by-type
    uv run python scripts/eval_retrieval.py --list                        # pipeline names

Pipelines are defined in src/finrag/pipeline.py. Each runs in three settings:
  single  the user picked the report: search only the question's document (FinanceBench
          "single document"; also the upper bound of any report filter)
  auto    reports chosen from the question by finrag.query_filter (company, year)
  shared  one index over all 84 reports, no filter (FinanceBench "shared vector store")

Prints recall@k / MRR / recall at a word budget per pipeline and setting, and saves the
per-question rankings to eval/results/<pipeline>_<split>.json so later analysis needs no
re-run. The test split is refused unless --final is given: it runs once, at the very end.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from finrag.db import connect
from finrag.documents import load_documents
from finrag.evalset import load_split
from finrag.metrics import first_hit_rank, hit_at_k, pages_of, recall_at_k, recall_at_words, reciprocal_rank
from finrag.pipeline import PIPELINES, Retriever
from finrag.query_filter import report_filter

KS = (5, 10, 20, 50)
BUDGETS = (1000, 2000, 4000)   # words of context the answering model would read
DEPTH = max(KS)                # 50: also the candidate list a reranker reorders
SETTINGS = ("single", "auto", "shared")
TYPES = ("metrics-generated", "domain-relevant", "novel-generated")
RESULTS = Path("eval/results")
DEFAULT = ["vec-fixed"]   # M2 baseline; vec-page needs `embed.py --strategies page` first


def summarize(rows: list[dict]) -> str:
    return (" ".join(f"{mean(r[f'recall@{k}'] for r in rows):>5.2f}" for k in KS)
            + f" {mean(r['rr'] for r in rows):>5.2f} "
            + " ".join(f"{mean(r[f'recall@{b}w'] for r in rows):>6.2f}" for b in BUDGETS))


HEADER = (" ".join(f"{'R@' + str(k):>5}" for k in KS) + f" {'MRR':>5} "
          + " ".join(f"{'R@' + str(b // 1000) + 'kw':>6}" for b in BUDGETS))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipelines", nargs="*", default=DEFAULT, choices=PIPELINES)
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    ap.add_argument("--final", action="store_true", help="required for --split test")
    ap.add_argument("--by-type", action="store_true", help="also print rows per question type")
    ap.add_argument("--list", action="store_true", help="list the pipelines and exit")
    args = ap.parse_args()
    if args.list:
        for p in PIPELINES.values():
            print(p)
        return
    if args.split == "test" and not args.final:
        ap.error("the test split runs once, at the end: add --final if this is that run")

    questions = load_split(args.split)
    documents = load_documents()
    filters = {q.id: report_filter(q.question, documents).docs for q in questions}
    scopes = {"single": lambda q: [q.doc_name], "auto": lambda q: filters[q.id], "shared": lambda q: None}

    table = []
    with connect() as conn:
        retriever = Retriever(conn)
        for name in args.pipelines:
            p = PIPELINES[name]
            rows = []
            for setting in args.settings:
                started = time.perf_counter()
                for q in questions:
                    hits = retriever.search(p, q.question, scopes[setting](q), DEPTH)
                    ranked, words, gold = pages_of(hits), [h.n_words for h in hits], set(q.evidence)
                    row = {"id": q.id, "type": q.question_type, "setting": setting, "gold": sorted(gold),
                           "first_hit_rank": first_hit_rank(ranked, gold), "rr": reciprocal_rank(ranked, gold),
                           "hit@5": hit_at_k(ranked, gold, 5), "ranked": ranked, "words": words}
                    row.update({f"recall@{k}": recall_at_k(ranked, gold, k) for k in KS})
                    row.update({f"recall@{b}w": recall_at_words(ranked, words, gold, b) for b in BUDGETS})
                    rows.append(row)
                ms = (time.perf_counter() - started) / len(questions) * 1000
                print(f"  {name:20} {setting:6} {ms:6.0f} ms per question")
            RESULTS.mkdir(parents=True, exist_ok=True)
            out = RESULTS / f"{name}_{args.split}.json"
            out.write_text(json.dumps({"pipeline": vars(p), "split": args.split, "rows": rows},
                                      separators=(",", ":")), encoding="utf-8")
            table.append((name, rows))

    print(f"\n{args.split} split, {len(questions)} questions; rankings saved to {RESULTS}/<pipeline>_{args.split}.json")
    for setting in args.settings:
        print(f"\n== {setting} ==")
        print(f"{'pipeline':20} {'questions':18} {HEADER}")
        for name, rows in table:
            groups = defaultdict(list)
            for r in rows:
                if r["setting"] == setting:
                    groups["all"].append(r)
                    groups[r["type"]].append(r)
            for t in ("all", *TYPES) if args.by_type else ("all",):
                print(f"{name:20} {t:18} {summarize(groups[t])}")


if __name__ == "__main__":
    main()
