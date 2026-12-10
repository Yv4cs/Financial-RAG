"""Which reports does a question talk about? Company and fiscal year, read from the question
with plain rules ($0, no LLM), then used to restrict the search to those reports.

M2 showed why: over all 84 reports, 42% of the top-5 chunks came from the right company's
*other* reports. A 2021 and a 2022 10-K describe the same business in nearly the same words,
so similarity search alone cannot tell the years apart; the question usually can ("FY2022").

Rules, kept deliberately simple:
- Company: its name or a common alias/ticker, as a whole word. Aliases come from general
  knowledge (tickers, short names), not from the eval questions, so they are not tuned to dev.
  All-caps aliases (tickers) and names that are also ordinary words ("Block") match only with
  the exact case.
- Year: "FY2022", "FY22", "Q2 2023", "Q2'2023", or any 19xx/20xx. The **latest** year wins:
  "between FY2021 and FY2022" is answered by the FY2022 report, which also shows FY2021.
- If the company has a report for that year, search those reports; if not (e.g. a forecast
  "for FY2023" lives in the FY2022 10-K), search all of the company's reports. No company
  found: no filter at all. A wrong filter hides the answer completely, so it only narrows
  when the question is explicit.
"""

import re
from functools import lru_cache
from dataclasses import dataclass

from finrag.documents import Document

ALIASES: dict[str, list[str]] = {
    "3M": ["MMM"],
    "AES Corporation": ["AES"],
    "AMD": ["Advanced Micro Devices"],
    "Activision Blizzard": ["Activision", "ATVI"],
    "Adobe": ["ADBE"],
    "Amazon": ["AMZN"],
    "Amcor": ["AMCR"],
    "American Express": ["AmEx", "AXP"],
    "American Water Works": ["American Water", "AWK"],
    "Best Buy": ["BBY"],
    "Block": ["Square", "SQ", "XYZ"],
    "Boeing": [],
    "CVS Health": ["CVS"],
    "Coca-Cola": ["Coca Cola", "Coke", "KO"],
    "Corning": ["GLW"],
    "Costco": [],
    "Foot Locker": ["Footlocker"],
    "General Mills": ["GIS"],
    "JPMorgan": ["JPM", "JP Morgan", "JPMorgan Chase"],
    "Johnson & Johnson": ["Johnson and Johnson", "JnJ", "J&J", "JNJ"],
    "Kraft Heinz": ["Kraft", "Heinz", "KHC"],
    "Lockheed Martin": ["Lockheed", "LMT"],
    "MGM Resorts": ["MGM"],
    "Microsoft": ["MSFT"],
    "Netflix": ["NFLX"],
    "Nike": ["NKE"],
    "Paypal": ["PYPL"],
    "PepsiCo": ["Pepsi", "PEP"],
    "Pfizer": ["PFE"],
    "Ulta Beauty": ["Ulta"],
    "Verizon": ["VZ"],
    "Walmart": ["Wal-Mart", "WMT"],
}
CASE_SENSITIVE = {"Block", "Square", "Coke", "Kraft"}  # ordinary English words as well


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("-", " "))


def _pattern(alias: str) -> re.Pattern:
    flags = 0 if alias.isupper() or alias in CASE_SENSITIVE else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(_norm(alias))}(?![A-Za-z0-9])", flags)


_COMPANY_PATTERNS = [(c, _pattern(a)) for c, aliases in ALIASES.items() for a in [c, *aliases]]
_YEAR_PATTERNS = [
    re.compile(r"\bFY\s?'?((?:19|20)\d{2})\b", re.IGNORECASE),
    re.compile(r"\bFY\s?'?(\d{2})\b", re.IGNORECASE),            # FY22
    re.compile(r"\bQ[1-4]\s?'?\s?((?:19|20)\d{2})\b", re.IGNORECASE),  # Q2 2023, Q2'2023, Q22023
    re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)"),
]


def companies_in(question: str) -> set[str]:
    q = _norm(question)
    return {c for c, p in _COMPANY_PATTERNS if p.search(q)}


def latest_year(question: str) -> int | None:
    years = []
    for p in _YEAR_PATTERNS:
        for m in p.finditer(question):
            y = int(m.group(1))
            years.append(2000 + y if y < 100 else y)
    return max(years, default=None)


@dataclass(frozen=True)
class ReportFilter:
    companies: frozenset[str]
    year: int | None
    docs: tuple[str, ...] | None   # None = no filter, search all reports


@lru_cache(maxsize=1024)
def _company_pattern(company: str) -> re.Pattern:
    return _pattern(company)


def report_filter(question: str, documents: list[Document]) -> ReportFilter:
    """Reports of the companies named in the question, of its latest year if there is one.
    Companies are recognised by the aliases above (FinanceBench) and, for uploaded reports of
    other companies, by the company name the user typed at upload."""
    companies = companies_in(question)
    q = _norm(question)
    companies |= {d.company for d in documents
                  if d.company not in ALIASES and _company_pattern(d.company).search(q)}
    year = latest_year(question)
    if not companies:
        return ReportFilter(frozenset(), year, None)
    of_company = [d for d in documents if d.company in companies]
    of_year = [d for d in of_company if d.fiscal_year == year]
    chosen = of_year or of_company
    return ReportFilter(frozenset(companies), year, tuple(sorted(d.doc_name for d in chosen)) or None)
