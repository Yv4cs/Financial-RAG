"""Turn an uploaded PDF into searchable chunks, in the background (M5.4). $0, no API.

The same steps that were measured on FinanceBench (M1-M3), for one document:
  read pages (layout extraction) -> fixed chunks of 300 words with the metadata header
  -> Qwen3-Embedding-0.6B vectors of "header + text" -> ready for the product pipeline.

Status, visible to the user: queued -> processing -> ready | failed (with a reason).
Each status change is its own committed transaction, so the UI sees progress while the
work goes on. Chunks and vectors are written in one transaction per step; a failure leaves
status 'failed' and the error, never a document stuck in 'processing'.

One worker thread for all workspaces: the embedding model needs ~2.3 GB of memory, and two
at once on a small server would run out. Documents wait their turn in 'queued'.
"""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
from psycopg_pool import ConnectionPool

from .chunking import chunk, header
from .db import workspace_transaction
from .documents import report_label
from .embed import MODELS, Embedder, index_key, to_pgvector
from .pdf import read_pages
from .pipeline import PRODUCT

log = logging.getLogger("finrag.ingestion")

EMBED_BLOCK = 256


class NoTextError(Exception):
    """The PDF has no text layer (a scan): we do not run OCR."""


def ingest(conn: psycopg.Connection, workspace_id: str, doc_name: str, pdf: Path,
           embedder: Embedder) -> int:
    """Read, chunk and embed one document of a workspace. Returns the chunk count. `conn` is
    an autocommit connection with dict rows (the app's pool)."""
    with workspace_transaction(conn, workspace_id):
        doc = conn.execute("SELECT company, doc_type, fiscal_year, quarter FROM documents WHERE doc_name = %s",
                           (doc_name,)).fetchone()
    if doc is None:
        raise LookupError(f"document {doc_name} not found in this workspace")
    label = report_label(doc["company"], doc["doc_type"], doc["fiscal_year"], doc["quarter"])

    pages = read_pages(pdf, "layout")
    if not any(p.text for p in pages):
        raise NoTextError("No text found in this PDF (a scan?). Scanned documents are not supported yet.")
    chunks = chunk(pages, PRODUCT.strategy)

    with workspace_transaction(conn, workspace_id):
        conn.execute("DELETE FROM chunks WHERE doc_name = %s", (doc_name,))   # a retry starts clean
        conn.execute("UPDATE documents SET page_count = %s, extraction = 'layout' WHERE doc_name = %s",
                     (len(pages), doc_name))
        # INSERT, not COPY: Postgres refuses COPY FROM into a table with row-level security.
        # executemany sends the rows in one pipeline, so it stays fast.
        with conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (doc_name, strategy, page, seq, section, header, text, n_words)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(doc_name, PRODUCT.strategy, c.page, c.seq, c.section, header(label, c.section), c.text, c.n_words)
                 for c in chunks])

    key = index_key(PRODUCT.embedder, PRODUCT.meta)
    limit = MODELS[PRODUCT.embedder].max_tokens
    with workspace_transaction(conn, workspace_id):
        rows = conn.execute("SELECT id, header, text FROM chunks WHERE doc_name = %s ORDER BY id",
                            (doc_name,)).fetchall()
        for start in range(0, len(rows), EMBED_BLOCK):
            block = rows[start:start + EMBED_BLOCK]
            texts = [f"{r['header']}\n{r['text']}" for r in block]
            vectors = embedder.passages(texts)
            n_tokens = embedder.count_tokens(texts)
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO embeddings (model, chunk_id, embedding, n_tokens, truncated)"
                    " VALUES (%s, %s, %s::vector, %s, %s)",
                    [(key, r["id"], to_pgvector(vec), n, n > limit) for r, vec, n in zip(block, vectors, n_tokens)])
    return len(chunks)


class Worker:
    """One background thread that ingests queued documents, oldest first."""

    def __init__(self, pool: ConnectionPool, storage: Path, embedder: Callable[[], Embedder]):
        self.pool = pool
        self.storage = storage
        self.embedder = embedder          # called lazily: the model loads on the first upload
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ingest")
        self.idle = threading.Event()
        self.idle.set()
        self._pending = 0
        self._lock = threading.Lock()

    def submit(self, workspace_id: str, doc_name: str) -> None:
        with self._lock:
            self._pending += 1
            self.idle.clear()
        self.executor.submit(self._run, str(workspace_id), doc_name)

    def resume(self) -> int:
        """Queue again what a restart interrupted. Returns how many."""
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT * FROM pending_documents()").fetchall()
        for r in rows:
            self.submit(r["workspace_id"], r["doc_name"])
        return len(rows)

    def _set(self, conn, workspace_id: str, doc_name: str, status: str, error: str | None = None) -> None:
        with workspace_transaction(conn, workspace_id):
            conn.execute("UPDATE documents SET status = %s, error = %s WHERE doc_name = %s",
                         (status, error, doc_name))

    def _run(self, workspace_id: str, doc_name: str) -> None:
        try:
            with self.pool.connection() as conn:
                with workspace_transaction(conn, workspace_id):
                    row = conn.execute("SELECT file_path FROM documents WHERE doc_name = %s", (doc_name,)).fetchone()
                if row is None:
                    return   # deleted while queued
                file_path = row["file_path"]
                self._set(conn, workspace_id, doc_name, "processing")
                try:
                    n = ingest(conn, workspace_id, doc_name, self.storage / file_path, self.embedder())
                    self._set(conn, workspace_id, doc_name, "ready")
                    log.info("ingested %s (%d chunks)", doc_name, n)
                except NoTextError as e:
                    self._set(conn, workspace_id, doc_name, "failed", str(e))
                except Exception as e:  # noqa: BLE001  any failure must end in a visible state
                    log.exception("ingestion of %s failed", doc_name)
                    self._set(conn, workspace_id, doc_name, "failed", f"{type(e).__name__}: {e}"[:500])
        finally:
            with self._lock:
                self._pending -= 1
                if self._pending == 0:
                    self.idle.set()

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)
