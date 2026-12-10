"""FinanceBench document metadata: which company, which report, which fiscal year.

This metadata goes on every chunk. The text of a balance sheet rarely says "Best Buy" or
"10-K" near the numbers, so without it a shared index over 84 reports cannot tell
Best Buy's FY2019 inventories from FY2018's, or from another retailer's.
"""

import json
import re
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

    @property
    def label(self) -> str:
        """Human description of the report, e.g. "Pfizer 10-Q quarterly report, Q2 fiscal 2023".

        The quarter and the 8-K date are only in the file name (PFIZER_2023Q2_10Q,
        AMCOR_2022_8K_dated-2022-07-01), so they are read from there.
        """
        quarter = re.search(r"(\d{4})Q([1-4])", self.doc_name)
        dated = re.search(r"dated[-_](\d{4}-\d{2}-\d{2})", self.doc_name)
        return report_label(self.company, self.doc_type, self.fiscal_year,
                            int(quarter.group(2)) if quarter else None, dated.group(1) if dated else None)


DOC_TYPES = ("10k", "10q", "8k", "earnings", "other")


def report_label(company: str, doc_type: str, fiscal_year: int, quarter: int | None = None,
                 dated: str | None = None) -> str:
    """The report part of every chunk header, for FinanceBench files and uploads alike."""
    kind = doc_type.lower()
    q = f"Q{quarter} " if quarter else ""
    if kind == "10k":
        return f"{company} 10-K annual report, fiscal year {fiscal_year}"
    if kind == "10q":
        return f"{company} 10-Q quarterly report, {q}fiscal {fiscal_year}"
    if kind == "8k":
        return f"{company} 8-K current report" + (f" dated {dated}" if dated else f", fiscal {fiscal_year}")
    if kind == "earnings":
        return f"{company} earnings release, {q}fiscal {fiscal_year}"
    return f"{company} report, {q}fiscal {fiscal_year}"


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
