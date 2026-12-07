"""PDF -> clean text, one entry per page.

The page index is the citation, so it is kept from the first step to the final answer:
`Page.index` is 0-based, exactly like FinanceBench `evidence_page_num` and PyMuPDF
(checked: Best Buy FY2019 inventories "5,409" sit on index 51). A PDF viewer shows that
page as 52 (`index + 1`), and the number printed at the bottom of the page ("50") is just
text written by the company.

Two extraction modes, compared in scripts/compare_extraction.py:
- "plain":  PyMuPDF's default reading order. Each table cell tends to land on its own line,
            so a value ends up far from its row label and its column header.
- "layout": words regrouped into visual rows, so a table row stays on one line:
            "Merchandise inventories  5,409  5,209".
"""

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

EXTRACTIONS = ("plain", "layout")

# Unicode dashes and the minus sign become "-", curly quotes become straight quotes, so
# keyword search matches "Shareholders' Equity" however the PDF typed it.
_CHAR_MAP = str.maketrans({
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    "−": "-", "‘": "'", "’": "'", "“": '"', "”": '"', "\x00": "",
})
_WIDE_GAP = re.compile(r"[ \t]{2,}")
_MONTH_DATE = re.compile(
    r"^(january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I
)
_YEARISH = re.compile(r"^[\s\d()$%,.\-]*$")  # "2019 (1)", "2018", "(in millions)" stripped of letters


@dataclass
class Page:
    index: int                      # 0-based, the citation
    text: str
    headings: set[str] = field(default_factory=set)


def normalize(text: str) -> str:
    """Make text searchable without changing what it says.

    NFKC turns non-breaking spaces (\\xa0, common in these PDFs) into normal spaces and
    ligatures ("ﬁ") into letters. Runs of spaces are kept as a two-space gap: in layout
    mode that gap is the only thing separating table columns.
    """
    text = unicodedata.normalize("NFKC", text).translate(_CHAR_MAP)
    lines = []
    for line in text.splitlines():
        line = _WIDE_GAP.sub("  ", line.strip())
        if line:
            lines.append(line)
    return "\n".join(lines)


def _is_heading(text: str, spans: list[dict]) -> bool:
    """A short, bold line that is not a date, a year or a page artefact.

    Column headers are bold too ("February 2, 2019", "2019 (1)"); they are excluded,
    otherwise every table would be cut into one-column pieces.
    """
    words = text.split()
    if not 1 <= len(words) <= 12 or len(text) > 100:
        return False
    if text.lower() == "table of contents" or _MONTH_DATE.match(text) or _YEARISH.match(text):
        return False
    if not any(len(w) >= 3 and w.isalpha() for w in re.findall(r"[A-Za-z]+", text)):
        return False
    visible = [s for s in spans if s["text"].strip()]
    return bool(visible) and all(s["flags"] & 16 or "bold" in s["font"].lower() for s in visible)


def page_headings(page: pymupdf.Page) -> set[str]:
    found = set()
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = normalize("".join(s["text"] for s in line["spans"]))
            if text and _is_heading(text, line["spans"]):
                found.add(text)
    return found


def layout_text(page: pymupdf.Page) -> str:
    """Rebuild visual rows from individual words.

    Words whose vertical centre falls inside the same row band are one row; they are joined
    left to right with one space, or two spaces where the horizontal gap is wider than about
    two characters (a column boundary). PyMuPDF's own sort=True mode was tried first: it
    keeps rows together but sometimes glues a number to the next column's word
    ("(4,970)net"), which breaks keyword search for both.
    """
    words = sorted(page.get_text("words"), key=lambda w: ((w[1] + w[3]) / 2, w[0]))
    rows: list[list[tuple]] = []
    band = (0.0, -1.0)
    for w in words:
        centre = (w[1] + w[3]) / 2
        if rows and band[0] <= centre <= band[1]:
            rows[-1].append(w)
        else:
            rows.append([w])
            band = (w[1], w[3])
    lines = []
    for row in rows:
        row.sort(key=lambda w: w[0])
        parts = [row[0][4]]
        for prev, w in zip(row, row[1:]):
            char = (prev[2] - prev[0]) / max(len(prev[4]), 1)
            parts.append(("  " if w[0] - prev[2] > 2 * char else " ") + w[4])
        lines.append("".join(parts))
    return "\n".join(lines)


def extract_page(page: pymupdf.Page, extraction: str) -> str:
    if extraction == "plain":
        return normalize(page.get_text("text"))
    if extraction == "layout":
        return normalize(layout_text(page))
    raise ValueError(f"extraction must be one of {EXTRACTIONS}, got {extraction!r}")


def read_pages(path: Path, extraction: str = "layout", headings: bool = True) -> list[Page]:
    with pymupdf.open(path) as doc:
        return [
            Page(i, extract_page(p, extraction), page_headings(p) if headings else set())
            for i, p in enumerate(doc)
        ]
