"""Postgres access: one database holds documents, chunks, and later vectors, users and tenants.

Connection string from FINRAG_DB_URL; the default matches docker-compose.yml (local only).
"""

import os
from pathlib import Path

import psycopg

DEFAULT_URL = "postgresql://finrag:finrag-local-only@127.0.0.1:5433/finrag"
SCHEMA = Path(__file__).with_name("schema.sql")


def connect() -> psycopg.Connection:
    return psycopg.connect(os.environ.get("FINRAG_DB_URL", DEFAULT_URL))


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
    conn.commit()
