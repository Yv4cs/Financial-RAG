"""Tenant isolation, enforced by Postgres row-level security (schema.sql, M5).

Two temporary workspaces, A and B, each get a document, a chunk and an embedding. Then, as
the app's role (finrag_app), every way of reading is tried from A: plain SELECTs without any
workspace filter, the vector search, a join, and writes aimed at B. A must see only its own
rows; B's must be invisible and untouchable. Needs the local Postgres (docker compose up -d
db); skipped if it is not running. Leaves nothing behind.
"""

import uuid

import psycopg
import pytest

from finrag.db import app_connect, connect, workspace_transaction
from finrag.retrieval import vector_search

VEC = "[" + ",".join(["0.1"] * 8) + "]"   # an 8-dimension vector: enough for a search


@pytest.fixture(scope="module")
def two_workspaces():
    try:
        owner = connect(autocommit=True)
        app = app_connect()
    except psycopg.OperationalError:
        pytest.skip("local Postgres is not running")
    ids = {}
    created = []
    try:   # clean up even when the setup itself fails half-way
        for name in ("A", "B"):
            ws = str(uuid.uuid4())
            doc = f"test_{name}_{ws[:8]}"
            owner.execute("INSERT INTO workspaces (id, name) VALUES (%s, %s)", (ws, f"test {name}"))
            created.append(ws)
            # Rows are written through the app role, the way the app will write them: no
            # workspace_id anywhere in the SQL, it comes from the transaction's setting.
            with workspace_transaction(app, ws):
                app.execute("INSERT INTO documents (doc_name, company, doc_type, fiscal_year, title)"
                            " VALUES (%s, %s, '10k', 2024, %s)", (doc, f"Company {name}", f"secret report {name}"))
                chunk_id = app.execute("INSERT INTO chunks (doc_name, strategy, page, seq, text, n_words)"
                                       " VALUES (%s, 'fixed', 0, 0, %s, 3) RETURNING id",
                                       (doc, f"revenue of {name}")).fetchone()[0]
                app.execute("INSERT INTO embeddings (model, chunk_id, embedding, n_tokens, truncated)"
                            " VALUES ('tenancy-test', %s, %s, 3, false)", (chunk_id, VEC))
            ids[name] = {"ws": ws, "doc": doc, "chunk": chunk_id}
        yield app, ids
    finally:
        for ws in created:
            owner.execute("DELETE FROM workspaces WHERE id = %s", (ws,))   # cascades
        app.close()
        owner.close()


def visible(app, ws, sql, params=()):
    with workspace_transaction(app, ws):
        return app.execute(sql, params).fetchall()


def test_plain_selects_without_any_filter_see_only_own_rows(two_workspaces):
    app, ids = two_workspaces
    a, b = ids["A"], ids["B"]
    docs = {r[0] for r in visible(app, a["ws"], "SELECT doc_name FROM documents")}
    assert a["doc"] in docs and b["doc"] not in docs
    chunks = {r[0] for r in visible(app, a["ws"], "SELECT id FROM chunks WHERE strategy = 'fixed'")}
    assert a["chunk"] in chunks and b["chunk"] not in chunks
    assert visible(app, a["ws"], "SELECT count(*) FROM embeddings WHERE model = 'tenancy-test'") == [(1,)]
    assert visible(app, a["ws"], "SELECT id FROM workspaces") == [(uuid.UUID(a["ws"]),)]
    # Asking for B's row by its exact id finds nothing.
    assert visible(app, a["ws"], "SELECT text FROM chunks WHERE id = %s", (b["chunk"],)) == []
    # The FinanceBench demo workspace is invisible from A too.
    assert visible(app, a["ws"], "SELECT count(*) FROM chunks WHERE doc_name = 'BESTBUY_2019_10K'") == [(0,)]


def test_vector_search_over_everything_returns_only_own_chunks(two_workspaces):
    app, ids = two_workspaces
    with workspace_transaction(app, ids["A"]["ws"]):
        hits = vector_search(app, VEC, "tenancy-test", "fixed", k=10)   # no document filter at all
    assert [h.chunk_id for h in hits] == [ids["A"]["chunk"]]


def test_writes_into_another_workspace_are_refused(two_workspaces):
    app, ids = two_workspaces
    a, b = ids["A"], ids["B"]
    with pytest.raises(psycopg.errors.InsufficientPrivilege):   # WITH CHECK fails
        with workspace_transaction(app, a["ws"]):
            app.execute("INSERT INTO chunks (workspace_id, doc_name, strategy, page, seq, text, n_words)"
                        " VALUES (%s, %s, 'fixed', 1, 0, 'planted', 1)", (b["ws"], b["doc"]))
    with workspace_transaction(app, a["ws"]):
        assert app.execute("UPDATE chunks SET text = 'changed' WHERE id = %s", (b["chunk"],)).rowcount == 0
        assert app.execute("DELETE FROM chunks WHERE id = %s", (b["chunk"],)).rowcount == 0
    assert visible(app, b["ws"], "SELECT text FROM chunks WHERE id = %s", (b["chunk"],)) == [("revenue of B",)]


def test_no_workspace_set_means_no_rows_and_no_writes(two_workspaces):
    app, ids = two_workspaces
    with app.transaction():
        assert app.execute("SELECT count(*) FROM chunks").fetchone() == (0,)
        assert app.execute("SELECT count(*) FROM users").fetchone() == (0,)
    # Refused either by the policy (workspace_id = NULL fails the check, Postgres tests this
    # first) or by NOT NULL: the point is that the row is not written anywhere.
    with pytest.raises((psycopg.errors.InsufficientPrivilege, psycopg.errors.NotNullViolation)):
        with app.transaction():
            app.execute("INSERT INTO conversations (title) VALUES ('orphan')")


def test_app_role_cannot_switch_off_the_wall(two_workspaces):
    app, ids = two_workspaces
    for statement in ("ALTER TABLE chunks DISABLE ROW LEVEL SECURITY", "SET row_security = off; SELECT count(*) FROM chunks",
                      "DROP POLICY tenant ON chunks"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            with workspace_transaction(app, ids["A"]["ws"]):
                app.execute(statement)
