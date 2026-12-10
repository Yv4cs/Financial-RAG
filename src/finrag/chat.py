"""Answer one question in a workspace: find sources, ask Claude (streamed), check, package (M5.5).

The same steps as the M4 test run, so its numbers hold here:
  question -> report filter over the workspace's ready documents (or the documents the user
  picked) -> Qwen3 vector search, top 10 fixed chunks -> Claude Haiku 5.5, prompt v2, chunks
  as search_result blocks with citations -> NOT FOUND check, cited pages, number check.

Streaming uses only the SDK's documented helpers: `text_stream` for the words as they come,
then `get_final_message()` for the whole message, whose text blocks carry the citations. So
the citations arrive with the last word, and the final message is exactly what M4 scored.
"""

import os
from collections.abc import Iterator
from dataclasses import dataclass, field

import psycopg

from .answer import NOT_FOUND, Source, build_request, cost_usd, final_answer, is_not_found, reply_text
from .documents import Document
from .embed import Embedder, index_key, to_pgvector
from .followup import TURNS, Turn
from .pipeline import PRODUCT
from .query_filter import report_filter
from .retrieval import vector_search
from .verify import cited_texts, flag_message, verify_answer

MODEL = os.getenv("FINRAG_ANSWER_MODEL", "claude-haiku-5-5")
EFFORT = os.getenv("FINRAG_ANSWER_EFFORT", "medium")
PROMPT = "v2"
K = 10   # chunks given to Claude: the M4 setting


@dataclass
class Found:
    sources: list[Source]
    titles: dict[str, str]          # doc_name -> title shown to the user
    docs: list[str] | None          # the documents searched
    how: str                        # "picked", "filter" or "all"


def ready_documents(conn: psycopg.Connection) -> list[dict]:
    return conn.execute("SELECT doc_name, title, company, doc_type, fiscal_year FROM documents"
                        " WHERE status = 'ready'").fetchall()


def find_sources(conn: psycopg.Connection, embedder: Embedder, question: str,
                 picked: list[str] | None = None) -> Found:
    """Top-K chunks for the question, in the current workspace (the caller's transaction)."""
    docs = ready_documents(conn)
    titles = {d["doc_name"]: d["title"] or d["doc_name"] for d in docs}
    if picked:
        names, how = [n for n in picked if n in titles], "picked"
    else:
        f = report_filter(question, [Document(d["doc_name"], d["company"], d["doc_type"], d["fiscal_year"], "")
                                     for d in docs])
        names, how = (list(f.docs), "filter") if f.docs else (list(titles), "all")
    if not names:
        return Found([], titles, names, how)
    qvec = to_pgvector(embedder.queries([question])[0])
    hits = vector_search(conn, qvec, index_key(PRODUCT.embedder, PRODUCT.meta), PRODUCT.strategy, K, names)
    rows = {r["id"]: r for r in conn.execute(
        "SELECT id, doc_name, page, header, text FROM chunks WHERE id = ANY(%s)", ([h.chunk_id for h in hits],))}
    sources = [Source(r["id"], r["doc_name"], r["page"], r["header"], r["text"])
               for r in (rows[h.chunk_id] for h in hits)]
    return Found(sources, titles, names, how)


@dataclass
class Reply:
    text: str
    final: str | None
    not_found: bool
    blocks: list[dict]             # [{"text": ..., "cites": [{"doc", "title", "page", "quote"}]}]
    pages: list[dict]              # distinct cited pages, in order: [{"doc", "title", "page"}]
    flag: str | None
    stop_reason: str
    usage: dict
    cost_usd: float
    request_id: str | None
    response: dict = field(repr=False)


def package(response: dict, sources: list[Source], titles: dict[str, str]) -> Reply:
    """Turn Claude's final message into what the UI and the database need. Pages are 1-based
    here (what a PDF viewer shows); the database keeps 0-based pages."""
    blocks, pages, seen = [], [], set()
    for b in response.get("content", []):
        if b.get("type") != "text":
            continue
        cites = []
        for c in b.get("citations") or []:
            i = c.get("search_result_index")
            if c.get("type") != "search_result_location" or i is None or i >= len(sources):
                continue
            s = sources[i]
            cite = {"doc": s.doc_name, "title": titles.get(s.doc_name, s.doc_name), "page": s.page + 1,
                    "quote": c.get("cited_text", "")}
            cites.append(cite)
            if (s.doc_name, s.page) not in seen:
                seen.add((s.doc_name, s.page))
                pages.append({k: cite[k] for k in ("doc", "title", "page")})
        blocks.append({"text": b.get("text", ""), "cites": cites})
    text = reply_text(response)
    final = final_answer(text)
    v = verify_answer(final or "", text, cited_texts(response), [s.text for s in sources])
    usage = response.get("usage") or {}
    counts = {k: n or 0 for k, n in usage.items() if n is None or isinstance(n, int)}   # skip nested details
    # Priced by the model we asked for: the response's model id may carry a dated suffix.
    return Reply(text, final, is_not_found(final), blocks, pages, flag_message(v), response.get("stop_reason", ""),
                 usage, cost_usd(MODEL, counts), response.get("id"), response)


def no_sources_reply(reason: str) -> Reply:
    text = f"{reason}\n\nFinal answer: {NOT_FOUND}"
    return Reply(text, NOT_FOUND, True, [{"text": text, "cites": []}], [], None, "no_call", {}, 0.0, None, {})


def stream_answer(client, question: str, found: Found) -> Iterator[tuple[str, object]]:
    """Yields ("text", delta) while Claude writes, then ("reply", Reply). No Claude call (and
    no cost) when there is nothing to search."""
    if not found.sources:
        why = ("No documents are ready in this workspace yet." if not found.titles else
               "None of the selected documents is ready." if found.how == "picked" else
               "Nothing relevant was found in this workspace's documents.")
        reply = no_sources_reply(why)
        yield "text", reply.text
        yield "reply", reply
        return
    req = build_request(MODEL, question, found.sources, EFFORT, PROMPT)
    with client.messages.stream(**req) as stream:
        for delta in stream.text_stream:
            yield "text", delta
        message = stream.get_final_message()
    response = message.to_dict()
    yield "reply", package(response, found.sources, found.titles)


def history(conn: psycopg.Connection, conversation_id) -> list[Turn]:
    """The conversation's earlier turns, oldest first, for the follow-up rewriter. Each turn's
    question is the standalone question it was searched with, so "and 2020?" after "and 2021?"
    still knows the company."""
    rows = conn.execute("SELECT role, content, search_query, final_answer FROM messages"
                        " WHERE conversation_id = %s ORDER BY id DESC LIMIT %s",
                        (conversation_id, 4 * TURNS)).fetchall()[::-1]
    turns: list[Turn] = []
    for r in rows:
        if r["role"] == "user":
            turns.append(Turn(r["content"], None))
        elif turns:
            turns[-1].question = r["search_query"] or turns[-1].question
            turns[-1].answer = r["final_answer"] or r["content"]
    return turns[-TURNS:]