"""Postgres access: one database holds documents, chunks, vectors, users and workspaces.

Two kinds of connection (see the M5 notes in schema.sql):
* connect(): the owner/superuser from FINRAG_DB_URL, for the ingest, embed and eval scripts.
  A superuser bypasses row-level security, so these scripts must only be run by the operator.
  The session is put in the FinanceBench demo workspace, so their inserts land there.
* app_connect(): the restricted role finrag_app from FINRAG_APP_DB_URL, for the web app.
  Row-level security applies; use workspace_transaction() for every request.

Defaults match docker-compose.yml (local only).
"""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import psycopg
from psycopg import sql

DEFAULT_URL = "postgresql://finrag:finrag-local-only@127.0.0.1:5433/finrag"
APP_ROLE = "finrag_app"
DEFAULT_APP_PASSWORD = "finrag-app-local-only"
DEFAULT_APP_URL = f"postgresql://{APP_ROLE}:{DEFAULT_APP_PASSWORD}@127.0.0.1:5433/finrag"
DEMO_WORKSPACE = "00000000-0000-0000-0000-000000000001"
SCHEMA = Path(__file__).with_name("schema.sql")


def connect(autocommit: bool = False, workspace: str = DEMO_WORKSPACE) -> psycopg.Connection:
    """Owner connection for scripts. autocommit=True: every statement commits on its own and
    `conn.transaction()` opens a real transaction. Without it, the first SELECT opens a
    transaction that stays open, and any later `conn.transaction()` is only a savepoint inside
    it: nothing is committed until the connection closes."""
    conn = psycopg.connect(os.environ.get("FINRAG_DB_URL", DEFAULT_URL), autocommit=True)
    conn.execute("SELECT set_config('app.workspace_id', %s, false)", (workspace,))  # whole session
    conn.autocommit = autocommit
    return conn


def app_connect() -> psycopg.Connection:
    """Connection as finrag_app: row-level security applies to everything it does."""
    return psycopg.connect(os.environ.get("FINRAG_APP_DB_URL", DEFAULT_APP_URL), autocommit=True)


@contextmanager
def workspace_transaction(conn: psycopg.Connection, workspace_id: str) -> Iterator[psycopg.Connection]:
    """One transaction scoped to a workspace. SET LOCAL ends with the transaction, so a pooled
    connection never carries one request's workspace into the next request."""
    with conn.transaction():
        conn.execute("SELECT set_config('app.workspace_id', %s, true)", (str(workspace_id),))
        yield conn


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"))
    ensure_app_role(conn, os.environ.get("FINRAG_APP_DB_PASSWORD", DEFAULT_APP_PASSWORD))
    conn.commit()


def ensure_app_role(conn: psycopg.Connection, password: str) -> None:
    """The app's login: may read and write rows, may not change the schema, is not the table
    owner and has NOBYPASSRLS, so the tenant policies always apply to it."""
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_ROLE,)).fetchone()
    verb = "ALTER" if exists else "CREATE"
    conn.execute(sql.SQL("{} ROLE {} LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE PASSWORD {}").format(
        sql.SQL(verb), sql.Identifier(APP_ROLE), sql.Literal(password)))
    role = sql.Identifier(APP_ROLE)
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(role))
    conn.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {}").format(role))
    conn.execute(sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(role))
    conn.execute(sql.SQL("GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO {}").format(role))
