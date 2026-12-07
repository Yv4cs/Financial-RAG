"""Compare "plain" and "layout" text extraction on hand-labelled table rows. $0, no API.

    uv run python scripts/compare_extraction.py

For each check in eval/table_checks.json (dev evidence pages only) and each extraction mode:
- row intact:   the value is on the same line as its row label ("Inventories  2,721  2,667").
- line gap:     how many lines separate the label from the value (0 = same line).
- chunk has all: in the chunk that holds the value, the label and the fiscal-year column
                header are present too, for the "fixed" and "heading" strategies. If either is
                missing, even a perfect search cannot give the model enough to answer.
Also checks that both modes keep exactly the same words on every page of these documents
(layout mode reorders text; it must never drop any).
"""

import json
from collections import Counter
from pathlib import Path

import pymupdf

from finrag.chunking import by_heading, fixed
from finrag.documents import PDF_DIR
from finrag.pdf import EXTRACTIONS, Page, extract_page, page_headings

CHECKS = json.loads(Path("eval/table_checks.json").read_text(encoding="utf-8"))["checks"]


def line_gap(text: str, label: str, value: str) -> int | None:
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l.lower().startswith(label.lower())]
    values = [i for i, l in enumerate(lines) if value in l]
    gaps = [v - s for s in starts for v in values if v >= s]  # the value comes after its label
    return min(gaps) if gaps else None


def chunk_has_all(chunks, check) -> bool:
    return any(
        check["value"] in c.text and check["label"].lower() in c.text.lower() and check["year"] in c.text
        for c in chunks
    )


def main() -> None:
    rows, totals = [], {m: Counter() for m in EXTRACTIONS}
    for chk in CHECKS:
        with pymupdf.open(PDF_DIR / f"{chk['doc']}.pdf") as doc:
            page = doc[chk["page"]]
            heads = page_headings(page)
            for mode in EXTRACTIONS:
                text = extract_page(page, mode)
                pg = [Page(chk["page"], text, heads)]
                gap = line_gap(text, chk["label"], chk["value"])
                res = {
                    "row": gap == 0,
                    "gap": gap,
                    "fixed": chunk_has_all(fixed(pg), chk),
                    "heading": chunk_has_all(by_heading(pg), chk),
                    "words": len(text.split()),
                }
                totals[mode].update({k: int(v) for k, v in res.items() if isinstance(v, bool)})
                totals[mode]["words"] += res["words"]
                rows.append((chk["doc"], chk["page"], chk["label"], mode, res))

    print(f"{'document':22} {'page':>4}  {'row label':34} {'mode':6}  row  gap  fixed  heading")
    for doc, p, label, mode, r in rows:
        gap = "-" if r["gap"] is None else r["gap"]
        print(f"{doc:22} {p:>4}  {label[:34]:34} {mode:6}  {'yes' if r['row'] else 'no':>3}  {gap:>3}  "
              f"{'yes' if r['fixed'] else 'no':>5}  {'yes' if r['heading'] else 'no':>7}")
    n = len(CHECKS)
    print(f"\nTotals over {n} checks:")
    for mode in EXTRACTIONS:
        t = totals[mode]
        print(f"  {mode:6}: row intact {t['row']}/{n}, fixed chunk has all {t['fixed']}/{n}, "
              f"heading chunk has all {t['heading']}/{n}, words on these pages {t['words']}")

    # Same words in both modes, on every page of every checked document.
    lost = 0
    for name in sorted({c["doc"] for c in CHECKS}):
        with pymupdf.open(PDF_DIR / f"{name}.pdf") as doc:
            for page in doc:
                a, b = (Counter(extract_page(page, m).split()) for m in EXTRACTIONS)
                if a != b:
                    lost += 1
                    print(f"  word mismatch: {name} page {page.number}: "
                          f"plain-only {sum((a - b).values())}, layout-only {sum((b - a).values())}")
    print(f"Pages where the two modes keep different words: {lost}")


if __name__ == "__main__":
    main()
