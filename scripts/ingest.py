"""Read the 84 FinanceBench PDFs, cut them into chunks, store them in Postgres. $0, no API.

    docker compose up -d db
    uv run python scripts/ingest.py                          # all documents, all 3 strategies
    uv run python scripts/ingest.py --docs BESTBUY_2019_10K  # one document
    uv run python scripts/ingest.py --extraction plain       # the losing mode, for comparison

Re-running is safe: each document is replaced inside one transaction, so a crash halfway
leaves the previous version in place, never a half-written document.
"""

import argparse
import time
from collections import Counter

from finrag.chunking import STRATEGIES, chunk, header
from finrag.db import connect, init_schema
from finrag.documents import load_documents
from finrag.pdf import EXTRACTIONS, read_pages


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", nargs="*", help="doc names (default: all 84)")
    ap.add_argument("--strategies", nargs="*", default=list(STRATEGIES), choices=STRATEGIES)
    ap.add_argument("--extraction", default="layout", choices=EXTRACTIONS)
    args = ap.parse_args()

    docs = load_documents()
    if args.docs:
        unknown = set(args.docs) - {d.doc_name for d in docs}
        if unknown:
            ap.error(f"unknown documents: {sorted(unknown)}")
        docs = [d for d in docs if d.doc_name in args.docs]

    totals: Counter = Counter()
    started = time.perf_counter()
    with connect() as conn:
        init_schema(conn)
        for i, d in enumerate(docs, 1):
            pages = read_pages(d.pdf, args.extraction)  # headings: section names for heading and fixed chunks
            empty = sum(1 for p in pages if not p.text)
            with conn.transaction():
                conn.execute("DELETE FROM documents WHERE doc_name = %s", (d.doc_name,))  # cascades to chunks
                conn.execute(
                    "INSERT INTO documents (doc_name, company, doc_type, fiscal_year, sector, page_count, extraction)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s)",
                    (d.doc_name, d.company, d.doc_type, d.fiscal_year, d.sector, len(pages), args.extraction),
                )
                counts = {}
                with conn.cursor() as cur, cur.copy(
                    "COPY chunks (doc_name, strategy, page, seq, section, header, text, n_words) FROM STDIN"
                ) as copy:
                    for strategy in args.strategies:
                        chunks = chunk(pages, strategy)
                        counts[strategy] = len(chunks)
                        for c in chunks:
                            copy.write_row((d.doc_name, strategy, c.page, c.seq, c.section, header(d.label, c.section),
                                            c.text, c.n_words))
            totals.update(counts)
            totals["pages"] += len(pages)
            totals["empty pages"] += empty
            print(f"[{i}/{len(docs)}] {d.doc_name}: {len(pages)} pages"
                  + (f" ({empty} without text)" if empty else "") + ", "
                  + ", ".join(f"{s} {n}" for s, n in counts.items()))
    print(f"\nDone in {time.perf_counter() - started:.0f}s: {len(docs)} documents, {totals['pages']} pages "
          f"({totals['empty pages']} without text), chunks: "
          + ", ".join(f"{s} {totals[s]}" for s in args.strategies))


if __name__ == "__main__":
    main()
