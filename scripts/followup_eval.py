"""M5.6: does rewriting a follow-up question find the right pages? 20 dev pairs (eval/followups.json).

For each pair the product search (report filter + Qwen3, top 10) is run with four queries:
  as asked     the follow-up alone ("What drove its revenue change that year?")
  whole chat   first question + follow-up as one query (the cheap alternative to a rewrite)
  rewritten    the follow-up made standalone by finrag.followup (one Haiku call)
  standalone   the target dev question itself: the best a rewrite can do
and scored against the target's FinanceBench evidence pages (recall@10, hit@10) and on whether
the report filter kept the target's report.

    uv run python scripts/followup_eval.py            # calls Claude for missing rewrites (~$0.001 each)
    uv run python scripts/followup_eval.py --no-api   # score cached rewrites only, $0

Rewrites are cached in data/followups/rewrites.json (gitignored: they contain FinanceBench text).
"""

import argparse
import json
from pathlib import Path

from finrag.answer import final_answer, reply_text
from finrag.db import connect
from finrag.documents import load_documents
from finrag.env import load_env_file
from finrag.evalset import load_split
from finrag.followup import Turn, rewrite
from finrag.metrics import hit_at_k, pages_of, recall_at_k
from finrag.pipeline import PRODUCT, Retriever
from finrag.query_filter import report_filter

PAIRS = Path("eval/followups.json")
M4_RUN = Path("data/answers/dev_haiku-5-5_auto_k10_medium_v2")
OUT = Path("data/followups")
SETTINGS = ("as asked", "whole chat", "rewritten", "standalone")
K = 10


def m4_answer(qid: str) -> str | None:
    path = M4_RUN / f"{qid}.json"
    if not path.exists():
        return None
    return final_answer(reply_text(json.loads(path.read_text(encoding="utf-8"))["response"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-api", action="store_true", help="use cached rewrites only")
    ap.add_argument("--max-usd", type=float, default=0.03, help="stop calling Claude past this spend")
    args = ap.parse_args()

    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))["pairs"]
    dev = {q.id: q for q in load_split("dev")}
    OUT.mkdir(parents=True, exist_ok=True)
    cache_path = OUT / "rewrites.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    client = None
    if not args.no_api:
        import anthropic
        load_env_file()
        client = anthropic.Anthropic(max_retries=3)
    spent = 0.0
    for p in pairs:
        key = f"{p['first']}|{p['followup']}"
        if key in cache or client is None:
            continue
        if spent >= args.max_usd:
            print(f"Spend cap ${args.max_usd} reached: stopping; re-run to continue.")
            break
        rw = rewrite(client, [Turn(dev[p["first"]].question, m4_answer(p["first"]))], p["followup"])
        cache[key] = {"question": rw.question, "rewritten": rw.rewritten, "cost_usd": rw.cost_usd, "usage": rw.usage}
        spent += rw.cost_usd
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"  {p['target'][-5:]} ${rw.cost_usd:.5f}  out {rw.usage.get('output_tokens')} tokens")
    if client is not None:
        print(f"Spent ${spent:.4f} on {sum(1 for _ in pairs)} pairs (cached ones free)\n")

    documents = load_documents()
    conn = connect()
    retriever = Retriever(conn)
    rows = []
    for p in pairs:
        target, first = dev[p["target"]], dev[p["first"]]
        cached = cache.get(f"{p['first']}|{p['followup']}")
        queries = {"as asked": p["followup"], "whole chat": f"{first.question}\n{p['followup']}",
                   "rewritten": cached["question"] if cached else None, "standalone": target.question}
        gold = set(target.evidence)
        row = {"target": p["target"], "kind": p["kind"], "rewrite": queries["rewritten"]}
        for setting, query in queries.items():
            if query is None:
                continue
            docs = report_filter(query, documents).docs
            ranked = pages_of(retriever.search(PRODUCT, query, docs, K))
            row[setting] = {"filter": "all" if docs is None else ("kept" if target.doc_name in docs else "wrong"),
                            "recall": recall_at_k(ranked, gold, K), "hit": hit_at_k(ranked, gold, K)}
        rows.append(row)
    conn.close()
    (OUT / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    print(f"{'setting':<12} {'n':>3} {'R@10':>6} {'hit@10':>7}  filter kept / all reports / wrong report")
    for s in SETTINGS:
        rs = [r[s] for r in rows if s in r]
        if not rs:
            continue
        n = len(rs)
        f = {v: sum(r["filter"] == v for r in rs) for v in ("kept", "all", "wrong")}
        print(f"{s:<12} {n:>3} {sum(r['recall'] for r in rs) / n:>6.2f} {sum(r['hit'] for r in rs) / n:>7.2f}"
              f"  {f['kept']:>2} / {f['all']:>2} / {f['wrong']:>2}")
    print("\nRewrites (follow-up -> standalone), recall@10 as asked -> rewritten -> standalone:")
    for p, r in zip(pairs, rows):
        if r["rewrite"] is None:
            continue
        print(f"- {r['target'][-5:]} [{r['kind']}] {r['as asked']['recall']:.1f} -> {r['rewritten']['recall']:.1f}"
              f" -> {r['standalone']['recall']:.1f}  filter {r['rewritten']['filter']}\n"
              f"    {p['followup']}\n    => {r['rewrite']}")


if __name__ == "__main__":
    main()
