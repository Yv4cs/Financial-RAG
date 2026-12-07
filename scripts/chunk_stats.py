"""What did ingestion produce? Chunk counts and sizes per strategy, and whether every dev
evidence page has text at all (a page without text, e.g. a scanned image, can never be
retrieved, whatever M2 and M3 do). $0, reads Postgres only.

    uv run python scripts/chunk_stats.py
"""

import json
from pathlib import Path
from statistics import median

from finrag.db import connect
from finrag.documents import load_questions


def pct(values: list[int], p: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))]


def main() -> None:
    dev = set(json.loads(Path("eval/split.json").read_text(encoding="utf-8"))["dev"])
    evidence = {
        (q["doc_name"], e["evidence_page_num"])
        for q in load_questions() if q["financebench_id"] in dev for e in q["evidence"]
    }
    with connect() as conn:
        docs, pages = conn.execute("SELECT count(*), coalesce(sum(page_count), 0) FROM documents").fetchone()
        print(f"{docs} documents, {pages} pages\n")
        print(f"{'strategy':9} {'chunks':>7} {'median':>7} {'p90':>6} {'max':>6}  words per chunk")
        for strategy, sizes in conn.execute(
            "SELECT strategy, array_agg(n_words) FROM chunks GROUP BY strategy ORDER BY strategy"
        ):
            print(f"{strategy:9} {len(sizes):>7} {median(sizes):>7.0f} {pct(sizes, .9):>6} {max(sizes):>6}")
        with_text = set(conn.execute("SELECT DISTINCT doc_name, page FROM chunks WHERE strategy = 'page'").fetchall())
    missing = sorted(evidence - with_text)
    print(f"\nDev evidence pages: {len(evidence)}, with text in the index: {len(evidence) - len(missing)}")
    for doc, page in missing:
        print(f"  no text: {doc} page {page}")


if __name__ == "__main__":
    main()
