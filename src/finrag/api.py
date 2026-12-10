"""HTTP API: sign-in, users, API keys, audit (M5.3), documents (M5.4), chat (M5.5), public /ask (M7).

    uv run uvicorn finrag.api:app --reload      # interactive docs: http://localhost:8000/docs

Every request that needs a caller runs like this:
  1. get_principal: the bearer token or X-API-Key -> Principal (user or key, role, workspace).
  2. require(role): 403 if the role is too low.
  3. workspace_db: a pooled connection as finrag_app with one transaction whose
     app.workspace_id is the caller's workspace. Row-level security limits every query in the
     endpoint to that workspace; an exception rolls the whole request back.
A row from another workspace is therefore not "forbidden" but simply absent: 404, which also
does not reveal that it exists.
"""

import hashlib
import json
import logging
import os
import threading
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import psycopg
import pymupdf
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer, OAuth2PasswordRequestForm
from fastapi.staticfiles import StaticFiles
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from . import auth, chat, followup
from .auth import AuthError, PolicyError, Principal
from .db import DEFAULT_APP_URL, workspace_transaction
from .documents import DOC_TYPES, PDF_DIR
from .embed import MODELS, Embedder
from .env import load_env_file
from .ingestion import Worker
from .pipeline import PRODUCT
from .ratelimit import limiter

load_env_file()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("finrag.api")

def make_pool() -> ConnectionPool:
    return ConnectionPool(os.environ.get("FINRAG_APP_DB_URL", DEFAULT_APP_URL), min_size=1, max_size=10,
                          kwargs={"autocommit": True, "row_factory": dict_row}, open=False)


pool = make_pool()   # replaced by a fresh, open pool at every start-up (lifespan below)
STORAGE = Path(os.getenv("FINRAG_STORAGE_DIR", "data/app/storage"))   # uploaded PDFs, one folder per workspace
MAX_UPLOAD_MB = 30
MAX_PAGES = 1000   # FinanceBench's longest 10-K has ~330 pages; this bounds the work one upload can cause

# Rate limits (M6, see ratelimit.py). Per minute unless named otherwise; FINRAG_RATE_<NAME> overrides.
ASK_PER_USER = limiter("ASK_PER_USER", 10, 60)              # a person asks a few questions a minute
ASK_PER_WORKSPACE = limiter("ASK_PER_WORKSPACE", 30, 60)    # a team, or a script with an API key
UPLOAD_PER_WORKSPACE = limiter("UPLOAD_PER_WORKSPACE", 30, 3600)   # one ingestion queue for everyone
LOGIN_PER_CLIENT = limiter("LOGIN_PER_CLIENT", 20, 300)     # many accounts from one address (lockout is per account)

_embedder: Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> Embedder:
    """The product embedding model, loaded once on first use (uploads now, questions in M5.5)."""
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = Embedder(MODELS[PRODUCT.embedder])
        return _embedder


worker = Worker(pool, STORAGE, get_embedder)


@asynccontextmanager
async def lifespan(_: FastAPI):
    # A closed pool or a shut-down worker cannot be reused, so each start-up builds new ones
    # (keeping the worker's storage and embedder, which tests replace).
    global pool, worker
    pool = make_pool()
    pool.open(wait=True, timeout=10)
    worker = Worker(pool, worker.storage, worker.embedder)
    if not os.getenv("FINRAG_JWT_SECRET"):
        log.warning("FINRAG_JWT_SECRET is not set: using a random secret, sessions end on restart.")
    resumed = worker.resume()
    if resumed:
        log.info("re-queued %d documents interrupted by a restart", resumed)
    if os.getenv("FINRAG_PRELOAD_MODEL", "1") == "1":
        # Load Qwen3 now, in the background, instead of on the first question (~12 s on the GPU,
        # longer on a CPU). The server answers requests meanwhile; a question asked before the
        # model is ready waits for it (get_embedder holds a lock).
        threading.Thread(target=get_embedder, name="preload-embedder", daemon=True).start()
    yield
    worker.shutdown()
    pool.close()


TAGS = [
    {"name": "public API", "description": "For other apps: one call, one JSON answer with page citations. "
                                          "Authenticate with the X-API-Key header."},
    {"name": "documents", "description": "Upload reports (PDF) and follow their processing."},
    {"name": "chat", "description": "Conversations with streamed answers (Server-Sent Events), used by the UI."},
    {"name": "auth", "description": "Sign-in for people."},
    {"name": "admin", "description": "Users, API keys, audit log and spend of the workspace."},
    {"name": "status"},
]
app = FastAPI(title="finrag", version="0.6.0", lifespan=lifespan, openapi_tags=TAGS,
              description="Ask questions about financial reports and get answers with page citations. "
                          "Each team works in its own workspace; its documents are invisible to every other.")

# Security headers (M6). The UI has no inline script or style, so the policy can be strict: only
# this origin's files run, nothing can frame the page, forms post only here. Not set on the
# PDF responses, where the browser's own viewer must run.
CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self';"
       " object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")
API_DOC_PAGES = {"/docs", "/redoc", "/docs/oauth2-redirect"}


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path in API_DOC_PAGES:   # FastAPI's docs pages load their script from a CDN
        response.headers.setdefault("X-Frame-Options", "DENY")
    elif response.headers.get("content-type", "").startswith(("text/html", "application/json", "text/css",
                                                             "text/javascript", "application/javascript")):
        response.headers.setdefault("Content-Security-Policy", CSP)
        response.headers.setdefault("X-Frame-Options", "DENY")
    return response


def client_address(request: Request) -> str:
    """The caller's IP. Behind a reverse proxy (FINRAG_TRUSTED_PROXY=1, e.g. on Render) every
    request comes from the proxy, so the last X-Forwarded-For entry, the one the proxy itself
    added, is used; earlier entries are written by the client and could be forged."""
    if os.getenv("FINRAG_TRUSTED_PROXY") == "1":
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(limit, key: str, what: str) -> None:
    wait = limit.hit(key)
    if wait is not None:
        raise HTTPException(429, f"Too many {what}. Try again in {int(wait) + 1} s.",
                            headers={"Retry-After": str(int(wait) + 1)})


UNAUTHORIZED = HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in, or send a valid X-API-Key header.",
                             headers={"WWW-Authenticate": "Bearer"})


# ------------------------------------------------------------------- dependencies

# Declared as security schemes (not plain headers) so the OpenAPI docs show an "Authorize" button.
API_KEY = APIKeyHeader(name="X-API-Key", auto_error=False, scheme_name="API key",
                       description="For integrations: a key from POST /api-keys")
BEARER = HTTPBearer(auto_error=False, scheme_name="Sign-in token",
                    description="For the chat UI: access_token from POST /auth/login")


def get_principal(bearer: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)] = None,
                  x_api_key: Annotated[str | None, Depends(API_KEY)] = None) -> Principal:
    with pool.connection() as conn:
        conn.row_factory = psycopg.rows.tuple_row   # auth.py reads rows by position
        try:
            if x_api_key:
                return auth.principal_from_api_key(conn, x_api_key)
            if bearer:
                return auth.principal_from_token(conn, bearer.credentials)
        except AuthError:
            raise UNAUTHORIZED from None
        finally:
            conn.row_factory = dict_row
    raise UNAUTHORIZED


def require(role: str):
    def check(who: Annotated[Principal, Depends(get_principal)]) -> Principal:
        if not who.can(role):
            raise HTTPException(status.HTTP_403_FORBIDDEN, f"This needs the '{role}' role.")
        return who
    return check


def workspace_db(who: Annotated[Principal, Depends(get_principal)]) -> Iterator[psycopg.Connection]:
    with pool.connection() as conn, workspace_transaction(conn, who.workspace_id):
        yield conn


Viewer = Annotated[Principal, Depends(require("viewer"))]
Member = Annotated[Principal, Depends(require("member"))]
Admin = Annotated[Principal, Depends(require("admin"))]
Db = Annotated[psycopg.Connection, Depends(workspace_db)]
Role = Literal["viewer", "member", "admin"]
KeyRole = Literal["viewer", "member"]


def hash_or_422(password: str) -> str:
    try:
        return auth.hash_password(password)
    except PolicyError as e:
        raise HTTPException(422, str(e)) from None


# --------------------------------------------------------------------------- auth

@app.get("/health", tags=["status"])
def health() -> dict:
    return {"ok": True}


@app.post("/auth/login", tags=["auth"])
def login(form: Annotated[OAuth2PasswordRequestForm, Depends()], request: Request) -> dict:
    """Email (in the `username` field, as OAuth2 requires) + password -> bearer token."""
    rate_limit(LOGIN_PER_CLIENT, client_address(request), "sign-in attempts")
    with pool.connection() as conn:
        conn.row_factory = psycopg.rows.tuple_row
        try:
            user = auth.authenticate(conn, form.username, form.password)
        except AuthError:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password, or the account is locked.",
                                headers={"WWW-Authenticate": "Bearer"}) from None
        finally:
            conn.row_factory = dict_row
    return {"access_token": auth.create_token(user), "token_type": "bearer",
            "expires_in": auth.TOKEN_HOURS * 3600,
            "user": {"email": user["email"], "role": user["role"]}}


@app.get("/auth/me", tags=["auth"])
def me(who: Viewer, db: Db) -> dict:
    ws = db.execute("SELECT id, name, is_demo FROM workspaces").fetchone()
    return {"name": who.name, "role": who.role, "kind": who.kind, "workspace": ws}


class PasswordChange(BaseModel):
    current_password: str
    new_password: str


@app.post("/auth/password", tags=["auth"])
def change_password(body: PasswordChange, who: Viewer) -> dict:
    if who.kind != "user":
        raise HTTPException(400, "API keys have no password.")
    new_hash = hash_or_422(body.new_password)
    with pool.connection() as conn:
        conn.row_factory = psycopg.rows.tuple_row
        try:
            auth.authenticate(conn, who.name, body.current_password)
        except AuthError:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "The current password is wrong.") from None
        with workspace_transaction(conn, who.workspace_id):
            conn.execute("UPDATE users SET password_hash = %s WHERE id = %s", (new_hash, who.id))
            auth.audit(conn, who.name, "password_changed")
    return {"ok": True}


# -------------------------------------------------------------------------- admin

USER_FIELDS = "id, email, name, role, active, created_at, last_login_at, locked_until"


class NewUser(BaseModel):
    email: str
    password: str
    role: Role = "member"
    name: str | None = None


class UserUpdate(BaseModel):
    role: Role | None = None
    active: bool | None = None
    password: str | None = None   # admin reset


@app.get("/users", tags=["admin"])
def list_users(who: Admin, db: Db) -> list[dict]:
    return db.execute(f"SELECT {USER_FIELDS} FROM users ORDER BY created_at").fetchall()


@app.post("/users", status_code=201, tags=["admin"])
def create_user(body: NewUser, who: Admin, db: Db) -> dict:
    # Emails are unique across all workspaces (sign-in is by email), so the existence check
    # must see every workspace: the SECURITY DEFINER lookup, not a SELECT under RLS.
    if db.execute("SELECT 1 FROM auth_user_by_email(%s)", (body.email,)).fetchone():
        raise HTTPException(409, "This email is already registered.")
    row = db.execute(f"INSERT INTO users (email, name, password_hash, role) VALUES (%s, %s, %s, %s)"
                     f" RETURNING {USER_FIELDS}",
                     (body.email.strip().lower(), body.name, hash_or_422(body.password), body.role)).fetchone()
    auth.audit(db, who.name, "user_created", email=row["email"], role=body.role)
    return row


@app.patch("/users/{user_id}", tags=["admin"])
def update_user(user_id: uuid.UUID, body: UserUpdate, who: Admin, db: Db) -> dict:
    user = db.execute("SELECT id, email FROM users WHERE id = %s", (user_id,)).fetchone()
    if user is None:
        raise HTTPException(404, "User not found.")
    if str(user_id) == who.id and (body.role not in (None, "admin") or body.active is False):
        raise HTTPException(400, "You cannot demote or disable yourself (keeps at least one admin).")
    changed = []
    if body.role:
        db.execute("UPDATE users SET role = %s WHERE id = %s", (body.role, user_id))
        changed.append(f"role={body.role}")
    if body.active is not None:
        db.execute("UPDATE users SET active = %s WHERE id = %s", (body.active, user_id))
        changed.append(f"active={body.active}")
    if body.password:
        db.execute("UPDATE users SET password_hash = %s, failed_logins = 0, locked_until = NULL WHERE id = %s",
                   (hash_or_422(body.password), user_id))
        changed.append("password reset")
    if changed:
        auth.audit(db, who.name, "user_updated", email=user["email"], changed=changed)
    return db.execute(f"SELECT {USER_FIELDS} FROM users WHERE id = %s", (user_id,)).fetchone()


class NewKey(BaseModel):
    name: str
    role: KeyRole = "member"


@app.get("/api-keys", tags=["admin"])
def list_keys(who: Admin, db: Db) -> list[dict]:
    return db.execute("SELECT id, name, prefix, role, created_at, last_used_at, revoked_at"
                      " FROM api_keys ORDER BY created_at").fetchall()


@app.post("/api-keys", status_code=201, tags=["admin"])
def create_key(body: NewKey, who: Admin, db: Db) -> dict:
    key, prefix, key_hash = auth.new_api_key()
    row = db.execute("INSERT INTO api_keys (name, prefix, key_hash, role, created_by) VALUES (%s, %s, %s, %s, %s)"
                     " RETURNING id", (body.name, prefix, key_hash, body.role, who.id if who.kind == "user" else None)
                     ).fetchone()
    auth.audit(db, who.name, "api_key_created", name=body.name, role=body.role)
    return {"id": row["id"], "name": body.name, "role": body.role, "key": key,
            "note": "Copy the key now: it is stored only as a hash and cannot be shown again."}


@app.delete("/api-keys/{key_id}", tags=["admin"])
def revoke_key(key_id: uuid.UUID, who: Admin, db: Db) -> dict:
    row = db.execute("UPDATE api_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL RETURNING name",
                     (key_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "API key not found.")
    auth.audit(db, who.name, "api_key_revoked", name=row["name"])
    return {"ok": True}


@app.get("/audit", tags=["admin"])
def audit_log(who: Admin, db: Db, limit: int = 200) -> list[dict]:
    return db.execute("SELECT at, actor, action, detail FROM audit_log ORDER BY id DESC LIMIT %s",
                      (min(max(limit, 1), 1000),)).fetchall()


# ------------------------------------------------------------------------- budget

def spent_today(db: psycopg.Connection) -> float:
    """Claude spend of the current workspace since 00:00 UTC (answers and question rewrites
    are both stored in messages.cost_usd)."""
    row = db.execute("SELECT coalesce(sum(cost_usd), 0) AS spent FROM messages"
                     " WHERE created_at >= date_trunc('day', now() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'").fetchone()
    return float(row["spent"])


def check_budget(db: psycopg.Connection) -> None:
    """Hard stop on Claude spend per workspace per UTC day: protects the bill from a runaway
    script or a leaked key. Called before every paid call (M5.5)."""
    budget = float(db.execute("SELECT daily_budget_usd FROM workspaces").fetchone()["daily_budget_usd"])
    if budget > 0 and spent_today(db) >= budget:
        raise HTTPException(429, f"This workspace's daily budget (${budget:.2f}) is used up. "
                                 "Try again tomorrow or ask the operator to raise it.")


@app.get("/usage", tags=["admin"])
def usage(who: Viewer, db: Db) -> dict:
    budget = float(db.execute("SELECT daily_budget_usd FROM workspaces").fetchone()["daily_budget_usd"])
    return {"spent_today_usd": round(spent_today(db), 4), "daily_budget_usd": budget}


# ---------------------------------------------------------------------- documents

DOC_FIELDS = ("doc_name AS id, title, company, doc_type, fiscal_year, quarter, status, error, page_count,"
              " ingested_at AS uploaded_at")


@app.post("/documents", status_code=202, tags=["documents"])
def upload(who: Member, file: Annotated[UploadFile, File()], company: Annotated[str, Form()],
           doc_type: Annotated[str, Form()], fiscal_year: Annotated[int, Form(ge=1990, le=2100)],
           quarter: Annotated[int | None, Form(ge=1, le=4)] = None,
           title: Annotated[str | None, Form()] = None) -> dict:
    """Upload a PDF report. Returns at once (202) with status 'queued'; poll GET /documents/{id}
    until 'ready' (a 10-K takes about a minute on a GPU, several on a CPU). Company, form and
    fiscal year go into every chunk header: they are what lets the search tell reports apart."""
    if doc_type not in DOC_TYPES:
        raise HTTPException(422, f"doc_type must be one of: {', '.join(DOC_TYPES)}")
    rate_limit(UPLOAD_PER_WORKSPACE, who.workspace_id, "uploads this hour")
    content = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not content.startswith(b"%PDF-"):   # trust the bytes, not the file name or the browser's content type
        raise HTTPException(415, "Upload a PDF file.")
    check_pdf(content)
    sha = hashlib.sha256(content).hexdigest()
    doc_name = f"u_{uuid.uuid4().hex}"
    rel_path = f"{who.workspace_id}/{doc_name}.pdf"

    # Own transaction instead of the Db dependency: the row must be committed before the
    # worker looks for it, and the dependency commits only after this function returns.
    with pool.connection() as conn:
        with workspace_transaction(conn, who.workspace_id):
            if conn.execute("SELECT is_demo FROM workspaces").fetchone()["is_demo"]:
                raise HTTPException(403, "The demo workspace is read-only.")
            same = conn.execute("SELECT doc_name, title FROM documents WHERE sha256 = %s", (sha,)).fetchone()
            if same:
                raise HTTPException(409, f"This file is already uploaded as '{same['title']}' ({same['doc_name']}).")
            path = STORAGE / rel_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)   # inside the transaction: if this fails, no row is left behind
            row = conn.execute(
                "INSERT INTO documents (doc_name, title, company, doc_type, fiscal_year, quarter, status,"
                " file_path, sha256, uploaded_by) VALUES (%s, %s, %s, %s, %s, %s, 'queued', %s, %s, %s)"
                f" RETURNING {DOC_FIELDS}",
                (doc_name, title or file.filename or doc_name, company.strip(), doc_type, fiscal_year, quarter,
                 rel_path, sha, who.id if who.kind == "user" else None)).fetchone()
            auth.audit(conn, who.name, "upload", doc=doc_name, title=row["title"], bytes=len(content))
    worker.submit(who.workspace_id, doc_name)
    return row


def check_pdf(content: bytes) -> None:
    """Open the PDF once before accepting it: refuse broken, password-protected and very long
    files now, with a clear message, instead of failing later in the queue."""
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise HTTPException(422, "This PDF is password-protected. Upload an unprotected copy.")
            if pdf.page_count > MAX_PAGES:
                raise HTTPException(413, f"This PDF has {pdf.page_count} pages; the limit is {MAX_PAGES}.")
    except HTTPException:
        raise
    except Exception:  # noqa: BLE001  any parser error means we cannot read it
        raise HTTPException(422, "This file could not be read as a PDF.") from None


@app.get("/documents", tags=["documents"])
def list_documents(who: Viewer, db: Db) -> list[dict]:
    return db.execute(f"SELECT {DOC_FIELDS} FROM documents ORDER BY company, fiscal_year DESC, doc_name").fetchall()


def _document(db: psycopg.Connection, doc_id: str) -> dict:
    row = db.execute(f"SELECT {DOC_FIELDS}, file_path FROM documents WHERE doc_name = %s", (doc_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Document not found.")
    return row


@app.get("/documents/{doc_id}", tags=["documents"])
def get_document(doc_id: str, who: Viewer, db: Db) -> dict:
    return {k: v for k, v in _document(db, doc_id).items() if k != "file_path"}


@app.get("/documents/{doc_id}/file", tags=["documents"])
def document_file(doc_id: str, who: Viewer, db: Db) -> FileResponse:
    """The PDF itself, shown inline: a citation links to /documents/{id}/file#page=N and the
    browser's PDF viewer opens that page."""
    doc = _document(db, doc_id)
    # Paths come from the database, written by upload() above, never from the request.
    path = STORAGE / doc["file_path"] if doc["file_path"] else PDF_DIR / f"{doc['id']}.pdf"   # demo: FinanceBench
    if not path.is_file():
        raise HTTPException(404, "The file of this document is missing.")
    return FileResponse(path, media_type="application/pdf", filename=f"{doc['title'] or doc['id']}.pdf",
                        content_disposition_type="inline")


@app.post("/documents/{doc_id}/file-link", tags=["documents"])
def document_file_link(doc_id: str, who: Viewer, db: Db) -> dict:
    """A short-lived URL of the PDF for the browser's viewer: append #page=N to open a page.
    (A plain link cannot carry the Authorization header.)"""
    _document(db, doc_id)   # 404 unless it is in the caller's workspace
    return {"url": f"/files/{auth.create_file_token(who, doc_id)}",
            "expires_in": auth.FILE_LINK_MINUTES * 60}


@app.get("/files/{token}", include_in_schema=False)
def file_by_link(token: str) -> FileResponse:
    with pool.connection() as conn:
        conn.row_factory = psycopg.rows.tuple_row
        try:
            claims = auth.file_token_claims(conn, token)
        except AuthError:
            raise HTTPException(404, "This link has expired. Open the citation again.") from None
        finally:
            conn.row_factory = dict_row
        with workspace_transaction(conn, claims["ws"]):
            doc = _document(conn, claims["doc"])
    path = STORAGE / doc["file_path"] if doc["file_path"] else PDF_DIR / f"{doc['id']}.pdf"
    if not path.is_file():
        raise HTTPException(404, "The file of this document is missing.")
    return FileResponse(path, media_type="application/pdf", filename=f"{doc['title'] or doc['id']}.pdf",
                        content_disposition_type="inline",
                        headers={"Cache-Control": "private, max-age=600", "Referrer-Policy": "no-referrer"})


@app.delete("/documents/{doc_id}", tags=["documents"])
def delete_document(doc_id: str, who: Admin, db: Db) -> dict:
    doc = _document(db, doc_id)
    if db.execute("SELECT is_demo FROM workspaces").fetchone()["is_demo"]:
        raise HTTPException(403, "The demo workspace is read-only.")
    db.execute("DELETE FROM documents WHERE doc_name = %s", (doc_id,))   # cascades to chunks and vectors
    auth.audit(db, who.name, "document_deleted", doc=doc_id, title=doc["title"])
    if doc["file_path"]:
        (STORAGE / doc["file_path"]).unlink(missing_ok=True)
    return {"ok": True}


# -------------------------------------------------------------------- conversations

class NewConversation(BaseModel):
    title: str | None = None
    doc_ids: list[str] | None = None   # search only these documents; None = automatic (report filter)


def _client():
    """The Anthropic client, created on first use (tests replace this function)."""
    global _anthropic
    if _anthropic is None:
        import anthropic
        _anthropic = anthropic.Anthropic(max_retries=3, timeout=120)   # retries 429/5xx with backoff
    return _anthropic


_anthropic = None
client_factory = _client


def _create_conversation(db: psycopg.Connection, who: Principal, title: str | None,
                         doc_ids: list[str] | None) -> dict:
    if doc_ids:
        known = {r["doc_name"] for r in db.execute("SELECT doc_name FROM documents WHERE doc_name = ANY(%s)",
                                                   (doc_ids,))}
        missing = sorted(set(doc_ids) - known)
        if missing:
            raise HTTPException(404, f"Documents not found: {', '.join(missing)}")
    return db.execute("INSERT INTO conversations (user_id, title, doc_names) VALUES (%s, %s, %s)"
                      " RETURNING id, title, doc_names AS doc_ids, created_at",
                      (who.id, title, doc_ids)).fetchone()


@app.post("/conversations", status_code=201, tags=["chat"])
def new_conversation(body: NewConversation, who: Viewer, db: Db) -> dict:
    return _create_conversation(db, who, body.title, body.doc_ids)


@app.get("/conversations", tags=["chat"])
def list_conversations(who: Viewer, db: Db) -> list[dict]:
    """The caller's own conversations, newest first."""
    return db.execute("SELECT id, title, doc_names AS doc_ids, created_at FROM conversations WHERE user_id = %s"
                      " ORDER BY created_at DESC LIMIT 200", (who.id,)).fetchall()


MESSAGE_FIELDS = ("id, role, content, search_query, final_answer, not_found, citations, flag, model, cost_usd,"
                  " created_at")


def _conversation(db: psycopg.Connection, conversation_id: uuid.UUID, who: Principal) -> dict:
    # Conversations are private to the person who started them, even inside a workspace.
    row = db.execute("SELECT id, title, doc_names AS doc_ids, created_at FROM conversations"
                     " WHERE id = %s AND user_id = %s", (conversation_id, who.id)).fetchone()
    if row is None:
        raise HTTPException(404, "Conversation not found.")
    return row


@app.get("/conversations/{conversation_id}", tags=["chat"])
def get_conversation(conversation_id: uuid.UUID, who: Viewer, db: Db) -> dict:
    conv = _conversation(db, conversation_id, who)
    conv["messages"] = db.execute(f"SELECT {MESSAGE_FIELDS} FROM messages WHERE conversation_id = %s ORDER BY id",
                                  (conversation_id,)).fetchall()
    return conv


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _start_question(who: Principal, conversation_id: uuid.UUID | None, question: str,
                    doc_ids: list[str] | None = None) -> tuple[dict, list]:
    """Everything that can fail with an HTTP status, before any paid call: rate limits, the
    conversation (404 if it is not the caller's; created when conversation_id is None, with
    doc_ids), the daily budget. Saves the question. One transaction: a refusal leaves nothing."""
    rate_limit(ASK_PER_USER, who.id, "questions this minute")
    rate_limit(ASK_PER_WORKSPACE, who.workspace_id, "questions this minute in this workspace")
    with pool.connection() as conn, workspace_transaction(conn, who.workspace_id):
        check_budget(conn)
        if conversation_id is None:
            conv = _create_conversation(conn, who, None, doc_ids)
            conversation_id = conv["id"]
        else:
            conv = _conversation(conn, conversation_id, who)
        earlier = chat.history(conn, conversation_id)
        conn.execute("INSERT INTO messages (conversation_id, role, content) VALUES (%s, 'user', %s)",
                     (conversation_id, question))
        if not conv["title"]:
            conn.execute("UPDATE conversations SET title = %s WHERE id = %s", (question[:80], conversation_id))
    return conv, earlier


def _answer(who: Principal, conv: dict, earlier: list, question: str) -> Iterator[tuple[str, dict]]:
    """The answer steps shared by the chat stream and POST /ask: yields ("sources", ...), then
    ("text", ...) pieces, then ("done", ...) once the reply is saved. Exceptions propagate."""
    # A follow-up is made standalone first; search and answer both use that version.
    rw = followup.rewrite(client_factory(), earlier, question)
    with pool.connection() as conn, workspace_transaction(conn, who.workspace_id):
        found = chat.find_sources(conn, get_embedder(), rw.question, conv["doc_ids"])
    yield "sources", {"search_query": rw.question, "rewritten": rw.rewritten, "how": found.how,
                      "documents": found.docs,
                      "pages": [{"doc": s.doc_name, "title": found.titles.get(s.doc_name), "page": s.page + 1}
                                for s in found.sources]}
    reply = None
    for kind, value in chat.stream_answer(client_factory(), rw.question, found):
        if kind == "text":
            yield "text", {"text": value}
        else:
            reply = value
    cost = reply.cost_usd + rw.cost_usd   # both count against the daily budget
    usage = {"answer": reply.usage or None, "rewrite": rw.usage or None}
    with pool.connection() as conn, workspace_transaction(conn, who.workspace_id):
        msg = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, search_query, final_answer, not_found,"
            " sources, citations, flag, model, usage, cost_usd)"
            " VALUES (%s, 'assistant', %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (conv["id"], reply.text, rw.question, reply.final, reply.not_found,
             Jsonb([{"chunk_id": s.chunk_id, "doc": s.doc_name, "page": s.page + 1} for s in found.sources]),
             Jsonb(reply.blocks), reply.flag, chat.MODEL if reply.usage else None, Jsonb(usage),
             cost)).fetchone()
        auth.audit(conn, who.name, "ask", conversation=str(conv["id"]), message=msg["id"],
                   cost_usd=round(cost, 6), not_found=reply.not_found, rewritten=rw.rewritten,
                   via="api" if who.kind == "api_key" else "chat")
    yield "done", {"message_id": msg["id"], "final_answer": reply.final, "not_found": reply.not_found,
                   "pages": reply.pages, "blocks": reply.blocks, "flag": reply.flag,
                   "stop_reason": reply.stop_reason, "cost_usd": round(cost, 6)}


@app.post("/conversations/{conversation_id}/messages", tags=["chat"])
def ask_in_conversation(conversation_id: uuid.UUID, body: Question, who: Viewer) -> StreamingResponse:
    """Ask a question. The answer streams back as Server-Sent Events:

      event: sources   the documents searched and the pages found (before Claude starts)
      event: text      a piece of the answer, as Claude writes it
      event: done      final answer, NOT FOUND or not, cited pages and blocks with citations,
                       number-check flag, cost; the message is saved by then
      event: error     something failed; the question stays saved, no answer is saved

    Checks that can fail with an HTTP status (conversation, budget) run before the stream starts.
    The budget check is not atomic: two questions sent at the same moment can both pass it, so
    a workspace can overshoot its daily budget by one answer per concurrent request (~$0.002).
    """
    conv, earlier = _start_question(who, conversation_id, body.question)

    def events() -> Iterator[str]:
        try:
            for event, data in _answer(who, conv, earlier, body.question):
                yield _sse(event, data)
        except Exception as e:  # noqa: BLE001  the stream has started: report the failure in it
            log.exception("answer failed in conversation %s", conversation_id)
            yield _sse("error", {"message": "The answer could not be completed. Please try again.",
                                 "kind": type(e).__name__})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ public API (M7)

class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000,
                          examples=["What was Best Buy's merchandise inventory at the end of FY2019?"])
    doc_ids: list[str] | None = Field(
        None, max_length=50,
        description="Search only these documents (ids from GET /documents). Leave out to let the app pick the "
                    "report from the question (company and year), or search all documents of the workspace.")
    conversation_id: uuid.UUID | None = Field(
        None, description="Continue an earlier /ask conversation (the id from its response): a follow-up like "
                          "\"and in 2018?\" is rewritten into a standalone question first. Leave out for a new "
                          "one. doc_ids is ignored here: the conversation keeps the documents it started with.")


class Citation(BaseModel):
    doc: str = Field(description="Document id")
    title: str
    page: int = Field(description="1-based page number, as a PDF viewer shows it")
    quote: str = Field(description="The text on that page the sentence relies on")


class AnswerPart(BaseModel):
    text: str
    citations: list[Citation]


class CitedPage(BaseModel):
    doc: str
    title: str
    page: int


class SearchInfo(BaseModel):
    query: str = Field(description="The question used for the search (a follow-up made standalone)")
    rewritten: bool
    how: Literal["picked", "filter", "all"] = Field(
        description="picked = the doc_ids given; filter = report chosen from the question; all = every document")
    documents: list[str] | None


class AskResponse(BaseModel):
    conversation_id: uuid.UUID
    message_id: int
    answer: str | None = Field(description="The short final answer, e.g. \"$5,409 million\"; "
                                           "\"NOT FOUND\" when the documents do not contain it")
    not_found: bool
    text: str = Field(description="The full reply, with the reasoning, as plain text")
    parts: list[AnswerPart] = Field(description="The reply split into pieces, each with its citations")
    pages: list[CitedPage] = Field(description="Every cited page once, in order")
    warning: str | None = Field(description="Set when a number in the answer was not found in the cited text: "
                                            "check it by hand")
    search: SearchInfo
    cost_usd: float


ASK_ERRORS = {
    401: {"description": "No or invalid X-API-Key (or bearer token)"},
    404: {"description": "A document in doc_ids or the conversation does not exist for this key"},
    429: {"description": "Rate limit or the workspace's daily budget reached; see the Retry-After header"},
    502: {"description": "The answer could not be completed (e.g. the model is overloaded); the question "
                       "is saved, no answer is. Retry later."},
}


@app.post("/ask", tags=["public API"], response_model=AskResponse, responses=ASK_ERRORS)
def ask(body: AskRequest, who: Viewer) -> AskResponse:
    """Answer a question from the workspace's reports, with page citations, as one JSON response.

    For integrations: authenticate with an API key (`X-API-Key` header, made by a workspace admin
    in `POST /api-keys`; a viewer key is enough). Each call is saved as a conversation, so it
    counts against the workspace's daily budget, appears in the audit log, and can be continued
    with `conversation_id`. Takes a few seconds: the whole answer is written before the response.
    For word-by-word streaming use `POST /conversations/{id}/messages` (Server-Sent Events).
    """
    conv, earlier = _start_question(who, body.conversation_id, body.question, body.doc_ids)
    conversation_id = conv["id"]
    try:
        result = dict(_answer(who, conv, earlier, body.question))
    except Exception:
        log.exception("answer failed in conversation %s", conversation_id)
        raise HTTPException(502, "The answer could not be completed. Please try again.") from None
    found, done = result["sources"], result["done"]
    return AskResponse(
        conversation_id=conversation_id, message_id=done["message_id"], answer=done["final_answer"],
        not_found=done["not_found"], text="".join(b["text"] for b in done["blocks"]),
        parts=[AnswerPart(text=b["text"], citations=b["cites"]) for b in done["blocks"]],
        pages=done["pages"], warning=done["flag"],
        search=SearchInfo(query=found["search_query"], rewritten=found["rewritten"], how=found["how"],
                          documents=found["documents"]),
        cost_usd=done["cost_usd"])

# ----------------------------------------------------------------------------- UI

STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The chat UI: one static page; it talks to the endpoints above with the bearer token."""
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})