"""FinanceBench document metadata: which company, which report, which fiscal year.

This metadata goes on every chunk. The text of a balance sheet rarely says "Best Buy" or
"10-K" near the numbers, so without it a shared index over 84 reports cannot tell
Best Buy's FY2019 inventories from FY2018's, or from another retailer's.
"""

import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path("data/raw/financebench")
PDF_DIR = DATA / "pdfs"


@dataclass(frozen=True)
class Document:
    doc_name: str        # e.g. BESTBUY_2019_10K, also the PDF file name
    company: str         # e.g. Best Buy
    doc_type: str        # 10k, 10q, 8k, earnings
    fiscal_year: int     # doc_period in FinanceBench
    sector: str

    @property
    def pdf(self) -> Path:
        return PDF_DIR / f"{self.doc_name}.pdf"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_questions() -> list[dict]:
    return _jsonl(DATA / "financebench_open_source.jsonl")


def load_documents() -> list[Document]:
    """The 84 documents the 150 questions use (the other 284 PDFs were never downloaded)."""
    used = {q["doc_name"] for q in load_questions()}
    docs = [
        Document(d["doc_name"], d["company"], d["doc_type"], int(d["doc_period"]), d["gics_sector"])
        for d in _jsonl(DATA / "financebench_document_information.jsonl")
        if d["doc_name"] in used
    ]
    return sorted(docs, key=lambda d: d.doc_name)
