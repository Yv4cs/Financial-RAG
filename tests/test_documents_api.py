"""M5.4: upload, background ingestion, status, file download, delete; across workspaces.

Needs the local Postgres; skipped if it is not running. Uses a fake embedder (same vector
size as Qwen3) so the test is fast and needs no GPU; the real model is exercised by hand
(see EXPERIMENTS.md). PDFs are generated here. $0. Removes everything at the end.
"""

import os
import secrets
import uuid

import numpy as np
import psycopg
import pymupdf
import pytest

os.environ.setdefault("FINRAG_JWT_SECRET", secrets.token_urlsafe(48))

from fastapi.testclient import TestClient  # noqa: E402

from finrag.db import DEMO_WORKSPACE, connect  # noqa: E402
from finrag.workspaces import create_workspace  # noqa: E402

PASSWORD = "correct horse battery"


class FakeEmbedder:
    dim = 1024

    def passages(self, texts, batch_size=64):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(len(texts), self.dim))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def count_tokens(self, texts):
        return [len(t.split()) for t in texts]


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=10)
        else:
            page.draw_rect(pymupdf.Rect(100, 100, 300, 300), fill=(0.5, 0.5, 0.5))   # a "scan": no text
    return doc.tobytes()


REPORT = make_pdf([("Consolidated Balance Sheets. Inventories 5,409. Total current assets 12,540. " * 30),
                   ("Results of Operations. Revenue grew 4%. Operating income 2,009. " * 30)])


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    try:
        owner = connect(autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("local Postgres is not running")
    from finrag import api
    storage = tmp_path_factory.mktemp("storage")
    api.STORAGE = storage
    api.worker.storage = storage
    api.worker.embedder = lambda: FakeEmbedder()
    tag = uuid.uuid4().hex[:8]
    spaces = {}
    demo_email = f"demo-member-{tag}@test.example"
    try:   # clean up even when the setup itself fails half-way
        for name in ("A", "B"):
            email = f"docs-{name.lower()}-{tag}@test.example"
            ws, _ = create_workspace(owner, f"docs {name} {tag}", email, PASSWORD)
            spaces[name] = {"ws": ws, "admin": email}
        with owner.transaction():
            owner.execute("SELECT set_config('app.workspace_id', %s, true)", (DEMO_WORKSPACE,))
            owner.execute("INSERT INTO users (email, password_hash, role) VALUES (%s, 'x', 'member')", (demo_email,))
        with TestClient(api.app) as client:
            yield client, api, spaces, tag, owner, demo_email
    finally:
        owner.execute("DELETE FROM users WHERE email = %s", (demo_email,))
        owner.execute("DELETE FROM audit_log WHERE actor = %s", (demo_email,))   # its logins, in the demo workspace
        for s in spaces.values():
            owner.execute("DELETE FROM audit_log WHERE workspace_id = %s", (s["ws"],))
            owner.execute("DELETE FROM workspaces WHERE id = %s", (s["ws"],))   # cascades to documents, chunks, vectors
        owner.close()


def headers(client, email):
    r = client.post("/auth/login", data={"username": email, "password": PASSWORD})
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def upload(client, h, content=REPORT, **form):
    data = {"company": "Acme", "doc_type": "10k", "fiscal_year": "2023", **form}
    return client.post("/documents", headers=h, data=data, files={"file": ("acme-10k.pdf", content, "application/pdf")})


def test_upload_is_ingested_in_the_background(env):
    client, api, spaces, _, owner, _ = env
    h = headers(client, spaces["A"]["admin"])
    r = upload(client, h)
    assert r.status_code == 202, r.text
    doc = r.json()
    assert doc["status"] == "queued" and doc["title"] == "acme-10k.pdf"
    assert api.worker.idle.wait(30)
    doc = client.get(f"/documents/{doc['id']}", headers=h).json()
    assert doc["status"] == "ready", doc["error"]
    assert doc["page_count"] == 2
    chunks, vectors, headers_ = owner.execute(
        "SELECT count(*), (SELECT count(*) FROM embeddings e JOIN chunks c ON c.id = e.chunk_id"
        "                  WHERE c.doc_name = %s AND e.model = 'qwen3-0.6b+meta'),"
        " min(header) FROM chunks WHERE doc_name = %s", (doc["id"], doc["id"])).fetchone()
    assert chunks > 0 and vectors == chunks
    assert headers_.startswith("Acme 10-K annual report, fiscal year 2023")
    assert {d["id"] for d in client.get("/documents", headers=h).json()} >= {doc["id"]}


def test_the_same_file_twice_is_refused(env):
    client, api, spaces, _, _, _ = env
    h = headers(client, spaces["A"]["admin"])
    other = make_pdf(["A different report with different words, page one. " * 20])
    assert upload(client, h, other).status_code == 202
    assert upload(client, h, other).status_code == 409
    api.worker.idle.wait(30)


def test_bad_uploads(env):
    client, _, spaces, _, _, _ = env
    h = headers(client, spaces["A"]["admin"])
    assert upload(client, h, b"MZ\x90\x00 not a pdf").status_code == 415
    assert upload(client, h, doc_type="annual").status_code == 422
    assert upload(client, h, fiscal_year="1850").status_code == 422


def test_scanned_pdf_fails_with_a_reason(env):
    client, api, spaces, _, _, _ = env
    h = headers(client, spaces["A"]["admin"])
    doc = upload(client, h, make_pdf(["", ""])).json()
    assert api.worker.idle.wait(30)
    doc = client.get(f"/documents/{doc['id']}", headers=h).json()
    assert doc["status"] == "failed" and "No text found" in doc["error"]


def test_roles_and_the_read_only_demo(env):
    client, _, spaces, tag, owner, demo_email = env
    h = headers(client, spaces["A"]["admin"])
    client.post("/users", headers=h, json={"email": f"docs-viewer-{tag}@test.example", "password": PASSWORD,
                                           "role": "viewer"})
    hv = headers(client, f"docs-viewer-{tag}@test.example")
    assert upload(client, hv).status_code == 403
    assert client.get("/documents", headers=hv).status_code == 200
    # The demo workspace: a member there can read the 84 FinanceBench reports but not upload.
    owner.execute("UPDATE users SET password_hash = %s WHERE email = %s",
                  (__import__("finrag.auth").auth.hash_password(PASSWORD), demo_email))
    hd = headers(client, demo_email)
    assert len(client.get("/documents", headers=hd).json()) == 84
    assert upload(client, hd).status_code == 403


def test_file_download_and_cross_workspace(env):
    client, api, spaces, _, _, _ = env
    ha, hb = headers(client, spaces["A"]["admin"]), headers(client, spaces["B"]["admin"])
    doc = upload(client, ha, make_pdf(["Workspace A private report. " * 20])).json()
    api.worker.idle.wait(30)
    r = client.get(f"/documents/{doc['id']}/file", headers=ha)
    assert r.status_code == 200 and r.content.startswith(b"%PDF-")
    assert r.headers["content-type"] == "application/pdf" and r.headers["content-disposition"].startswith("inline")
    for path in (f"/documents/{doc['id']}", f"/documents/{doc['id']}/file"):
        assert client.get(path, headers=hb).status_code == 404
    assert client.delete(f"/documents/{doc['id']}", headers=hb).status_code == 404
    assert doc["id"] not in {d["id"] for d in client.get("/documents", headers=hb).json()}


def test_delete_removes_rows_and_file(env):
    client, api, spaces, _, owner, _ = env
    h = headers(client, spaces["A"]["admin"])
    doc = upload(client, h, make_pdf(["To be deleted. " * 30])).json()
    api.worker.idle.wait(30)
    path = api.STORAGE / spaces["A"]["ws"] / f"{doc['id']}.pdf"
    assert path.is_file()
    assert client.delete(f"/documents/{doc['id']}", headers=h).status_code == 200
    assert not path.exists()
    assert owner.execute("SELECT count(*) FROM chunks WHERE doc_name = %s", (doc["id"],)).fetchone() == (0,)


def test_restart_resumes_queued_documents(env):
    client, api, spaces, _, owner, _ = env
    ws = spaces["B"]["ws"]
    name = f"u_{uuid.uuid4().hex}"
    (api.STORAGE / ws).mkdir(parents=True, exist_ok=True)
    (api.STORAGE / ws / f"{name}.pdf").write_bytes(make_pdf(["Left in the queue by a crash. " * 30]))
    with owner.transaction():   # as if the server died after the upload, before the worker ran
        owner.execute("SELECT set_config('app.workspace_id', %s, true)", (ws,))
        owner.execute("INSERT INTO documents (doc_name, title, company, doc_type, fiscal_year, status, file_path)"
                      " VALUES (%s, 'crashed', 'Beta', '10q', 2024, 'processing', %s)", (name, f"{ws}/{name}.pdf"))
    assert api.worker.resume() >= 1
    assert api.worker.idle.wait(30)
    status = owner.execute("SELECT status FROM documents WHERE doc_name = %s", (name,)).fetchone()[0]
    assert status == "ready"


def test_file_links_for_the_pdf_viewer(env):
    client, api, spaces, _, _, _ = env
    ha, hb = headers(client, spaces["A"]["admin"]), headers(client, spaces["B"]["admin"])
    doc = upload(client, ha, make_pdf(["Linked report. " * 40])).json()
    api.worker.idle.wait(30)
    link = client.post(f"/documents/{doc['id']}/file-link", headers=ha).json()
    r = client.get(link["url"])   # no Authorization header: the way the browser opens it
    assert r.status_code == 200 and r.content.startswith(b"%PDF-")
    token = link["url"].rsplit("/", 1)[1]
    assert client.get("/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 401   # not a sign-in
    assert client.post(f"/documents/{doc['id']}/file-link", headers=hb).status_code == 404            # other workspace
    assert client.get(link["url"][:-3] + "abc").status_code == 404                                      # tampered


def test_the_ui_is_served(env):
    client = env[0]
    page = client.get("/")
    assert page.status_code == 200 and "<title>finrag" in page.text
    assert "<script>" not in page.text   # no inline script: the page works under a strict CSP (M6)
    for path in ("/static/app.js", "/static/style.css"):
        assert client.get(path).status_code == 200
