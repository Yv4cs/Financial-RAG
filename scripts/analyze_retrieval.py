"""Read saved retrieval rankings and explain them. $0, no GPU, no re-run.

    uv run python scripts/analyze_retrieval.py vec-fixed vec-meta          # pipelines, dev
    uv run python scripts/analyze_retrieval.py --file eval/results/m2_retrieval_bge-small_dev.json

1. Where do the top-5 chunks come from: the right report, the right company's other
   reports (another year, a 10-Q), or another company? Decides between metadata work
   (filters, headers) and ranking work (reranker, better embeddings).
2. Pipeline vs pipeline, question by question: with 50 questions, an average difference of
   a few points can be 2-3 questions. Wins / ties / losses on the rank of the first
   evidence chunk show whether a gap is real.
3. Questions whose evidence no pipeline finds in its top 50 (inside the right report).
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from finrag.documents import load_documents


def load(args) -> dict[str, list[dict]]:
    """{pipeline name: rows}. The M2 file holds 3 strategies in one file: split them."""
    if args.file:
        rows = json.loads(Path(args.file).read_text(encoding="utf-8"))["rows"]
        out = defaultdict(list)
        for r in rows:
            out[r.get("strategy", "rows")].append(r)
        return dict(out)
    return {name: json.loads(Path(f"eval/results/{name}_{args.split}.json").read_text(encoding="utf-8"))["rows"]
            for name in args.pipelines}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pipelines", nargs="*", default=["vec-fixed"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--file", help="one results file (e.g. the M2 one) instead of pipeline names")
    args = ap.parse_args()
    runs = load(args)
    company = {d.doc_name: d.company for d in load_documents()}
    settings = [s for s in ("single", "auto", "shared") if any(r["setting"] == s for rs in runs.values() for r in rs)]

    print("1. Top-5 chunks: which report do they come from?")
    print(f"{'pipeline':20} {'setting':7} {'right report':>13} {'same company, other report':>27} {'other company':>14}")
    for name, rows in runs.items():
        for setting in settings:
            if setting == "single":
                continue  # always the right report
            c = Counter()
            for r in rows:
                if r["setting"] == setting:
                    doc = r["gold"][0][0]
                    for d, _ in r["ranked"][:5]:
                        c["right" if d == doc else "company" if company[d] == company[doc] else "other"] += 1
            n = sum(c.values()) or 1
            print(f"{name:20} {setting:7} {c['right'] / n:>13.0%} {c['company'] / n:>27.0%} {c['other'] / n:>14.0%}")

    print("\n2. Head to head: first evidence chunk ranked higher (questions won / tied / lost)")
    rank = {(name, s): {r["id"]: r["first_hit_rank"] or 10**6 for r in rows if r["setting"] == s}
            for name, rows in runs.items() for s in settings}
    for setting in settings:
        for a, b in combinations(runs, 2):
            ra, rb = rank[(a, setting)], rank[(b, setting)]
            win = sum(ra[q] < rb[q] for q in ra)
            lose = sum(ra[q] > rb[q] for q in ra)
            print(f"  {setting:6} {a:20} vs {b:20}: {win:>2} / {len(ra) - win - lose:>2} / {lose:>2}")

    print("\n3. Single report: evidence not in the top 50 of any pipeline:")
    found = defaultdict(bool)
    types = {}
    for rows in runs.values():
        for r in rows:
            if r["setting"] == "single":
                found[r["id"]] |= r["first_hit_rank"] is not None
                types[r["id"]] = r["type"]
    for qid in sorted(q for q, f in found.items() if not f):
        print(f"  {qid} ({types[qid]})")


if __name__ == "__main__":
    main()
