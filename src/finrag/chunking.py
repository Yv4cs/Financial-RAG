"""Three ways to cut pages into chunks. M2 measures which one finds the evidence page best.

Rules shared by all three:
- A chunk never crosses a page boundary, so every chunk has exactly one page to cite.
- Cuts happen between lines, never inside one (except a single line longer than a chunk).
  With layout extraction a table row is one line, so "Merchandise inventories 5,409 5,209"
  is never split from its label.
- Sizes are in words. Financial text costs roughly 1.3 to 1.6 tokens per word (numbers
  split into several tokens); M2 checks the real token counts against the embedding
  model's limit (512 tokens for bge-small), because text past the limit is silently cut.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from finrag.pdf import Page

STRATEGIES = ("page", "fixed", "heading")
FIXED_WORDS = 300       # target size of a "fixed" chunk
FIXED_OVERLAP = 50      # words repeated from the end of the previous chunk
MIN_SECTION_WORDS = 30  # a "heading" section shorter than this is merged into the next one


@dataclass(frozen=True)
class Chunk:
    page: int            # 0-based page index (the citation)
    seq: int             # position of the chunk within its page
    text: str
    section: str | None  # nearest heading above the chunk, if known

    @property
    def n_words(self) -> int:
        return len(self.text.split())


def _words(line: str) -> int:
    return len(line.split())


def split_lines(lines: list[str], size: int = FIXED_WORDS, overlap: int = FIXED_OVERLAP) -> list[str]:
    """Greedy line packing: fill a chunk up to `size` words, then start the next one with the
    last whole lines of the previous chunk, at most `overlap` words. No chunk exceeds `size`."""
    return [text for text, _ in split_lines_at(lines, size, overlap)]


def split_lines_at(lines: list[str], size: int = FIXED_WORDS,
                   overlap: int = FIXED_OVERLAP) -> list[tuple[str, int]]:
    """`split_lines`, plus the index in `lines` where each chunk starts (to find its heading)."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces: list[tuple[int, str]] = []  # (index of the source line, text)
    for i, line in enumerate(lines):  # a single line longer than a chunk is cut into word windows
        words = line.split()
        if len(words) <= size:
            pieces.append((i, line))
        else:
            pieces.extend((i, " ".join(words[j:j + size])) for j in range(0, len(words), size))

    def n(ps: list[tuple[int, str]]) -> int:
        return sum(_words(t) for _, t in ps)

    chunks: list[list[tuple[int, str]]] = []
    current: list[tuple[int, str]] = []
    fresh = 0  # lines in `current` that are not overlap from the previous chunk
    for piece in pieces:
        if current and fresh and n(current) + _words(piece[1]) > size:
            chunks.append(current)
            tail: list[tuple[int, str]] = []
            for prev in reversed(current):  # carry whole lines back, at most `overlap` words
                if n(tail) + _words(prev[1]) > overlap:
                    break
                tail.insert(0, prev)
            if n(tail) + _words(piece[1]) > size:
                tail = []  # the next line is so long that overlap would push the chunk over `size`
            current, fresh = tail, 0
        current.append(piece)
        fresh += 1
    if current and fresh:
        chunks.append(current)
    return [("\n".join(t for _, t in c), c[0][0]) for c in chunks]


def by_page(pages: Iterable[Page]) -> list[Chunk]:
    """One chunk per page: complete context, but one vector has to stand for a whole page."""
    return [Chunk(p.index, 0, p.text, None) for p in pages if p.text]


def fixed(pages: Iterable[Page], size: int = FIXED_WORDS, overlap: int = FIXED_OVERLAP) -> list[Chunk]:
    """About `size` words per chunk, with `overlap` words repeated across each cut.

    The cuts ignore headings, but each chunk still records the bold heading in effect where it
    starts (carried across pages), e.g. "Consolidated Statement of Cash Flows" for a chunk
    that begins mid-table. M3 puts it in the chunk's metadata header.
    """
    out = []
    section: str | None = None  # carried across pages
    for p in pages:
        lines = p.text.splitlines()
        in_effect = []  # heading in effect at each line
        for line in lines:
            if line in p.headings:
                section = line
            in_effect.append(section)
        for seq, (text, start) in enumerate(split_lines_at(lines, size, overlap)):
            out.append(Chunk(p.index, seq, text, in_effect[start]))
    return out


def by_heading(pages: Iterable[Page], max_words: int = FIXED_WORDS) -> list[Chunk]:
    """Cut at bold headings ("Consolidated Balance Sheets", "Item 7. ..."). Text before the
    first heading on a page keeps the last heading of the previous page as its section.
    Sections longer than `max_words` are split like `fixed`."""
    out = []
    section: str | None = None  # carried across pages
    for p in pages:
        groups: list[dict] = []  # {"section", "has_heading", "lines"}
        for line in p.text.splitlines():
            is_heading = line in p.headings
            if is_heading:
                section = line
            last = groups[-1] if groups else None
            if last is None:
                groups.append({"section": section, "has_heading": is_heading, "lines": [line]})
            elif is_heading and sum(map(_words, last["lines"])) >= MIN_SECTION_WORDS:
                groups.append({"section": section, "has_heading": True, "lines": [line]})
            else:
                # Body text, or a heading that follows a tiny group (a title, a heading on
                # its own, "$ in millions", the column dates): keep them together.
                last["lines"].append(line)
                if is_heading and not last["has_heading"]:
                    last["section"], last["has_heading"] = line, True
        seq = 0
        for g in groups:
            for text in split_lines(g["lines"], max_words, overlap=0):
                out.append(Chunk(p.index, seq, text, g["section"]))
                seq += 1
    return out


def header(doc_label: str, section: str | None) -> str:
    """Metadata header of a chunk: which report, and which part of it.

    The chunk text of a balance sheet says "Total current assets 23,717" but rarely "Nike",
    "10-K" or "fiscal 2019". The header adds exactly that, so embeddings, keyword search and
    the reranker can tell one company's or one year's report from another's.
    """
    return f"{doc_label} | {section}" if section else doc_label


def chunk(pages: list[Page], strategy: str) -> list[Chunk]:
    if strategy == "page":
        return by_page(pages)
    if strategy == "fixed":
        return fixed(pages)
    if strategy == "heading":
        return by_heading(pages)
    raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
