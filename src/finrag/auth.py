"""Sign-in, API keys and roles, ported from P1 (DocExtraction) onto Postgres and workspaces.

Two kinds of callers, one check (`Principal.can(role)`):

  People    email + password  -> JWT, 8 h          (Authorization: Bearer ...)
  Machines  an API key                             (X-API-Key: frg_...)

Roles, each one includes the rights of the one before it:

  viewer    ask questions, read documents and conversations
  member    + upload documents
  admin     + manage users and API keys, read the audit log

What changed from P1, and why:
  - Every caller belongs to one workspace. The JWT carries the user id *and* the workspace id;
    the user is then re-read inside that workspace's transaction, so row-level security also
    checks the token: a token whose user is not in its workspace finds no user and gets 401.
  - Sign-in by email and API-key lookup happen before the workspace is known, so they go
    through two SECURITY DEFINER functions (schema.sql) that return only the one matching row.

Kept from P1 (FastAPI security docs, OWASP, NIST SP 800-63B):
  - Passwords: Argon2id (pwdlib), at least 12 characters, never stored or logged in clear.
  - API keys: 32 random bytes, stored as SHA-256 (random and long, so a fast hash is safe and
    lets us look the key up by its hash); shown once.
  - Role and "active" are re-read on every request: disabling a user works at once.
  - 5 wrong passwords lock the account for 15 minutes; the same error, and the same Argon2
    work, for "no such email" and "wrong password", so emails cannot be discovered.
"""

import hashlib
import logging
import uuid
import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
import psycopg
from pwdlib import PasswordHash

from .db import workspace_transaction

log = logging.getLogger("finrag.auth")

ROLES = ("viewer", "member", "admin")
TOKEN_HOURS = 8
MAX_FAILED_LOGINS = 5
LOCK_MINUTES = 15
MIN_PASSWORD_LENGTH = 12
KEY_PREFIX = "frg_"

hasher = PasswordHash.recommended()  # Argon2id
_DUMMY_HASH = hasher.hash("timing-equaliser")  # verified for unknown emails: both paths cost the same
_EPHEMERAL_SECRET = secrets.token_urlsafe(48)


class AuthError(Exception):
    """Wrong credentials, locked account, bad token or key: the API turns it into 401."""


class PolicyError(ValueError):
    """A password that breaks the policy: the API turns it into 422."""


def jwt_secret() -> str:
    secret = os.getenv("FINRAG_JWT_SECRET")
    if not secret:
        return _EPHEMERAL_SECRET  # works, but every restart signs everyone out: production must set it
    if len(secret) < 32:  # RFC 7518: an HS256 key must be at least 256 bits
        raise RuntimeError("FINRAG_JWT_SECRET must be at least 32 characters. "
                           "Generate one: python -c \"import secrets; print(secrets.token_urlsafe(48))\"")
    return secret


@dataclass(frozen=True)
class Principal:
    """Who is calling: a signed-in person or an API key, and in which workspace."""
    id: str
    workspace_id: str
    name: str   # email for people, "key:<name>" for API keys: written into the audit log
    role: str
    kind: str   # "user" | "api_key"

    def can(self, role: str) -> bool:
        return ROLES.index(self.role) >= ROLES.index(role)


# ------------------------------------------------------------------------ passwords

def check_password_policy(password: str) -> None:
    # Length beats complexity rules (NIST SP 800-63B): a long passphrase is easy to remember and hard to guess.
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PolicyError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")


def hash_password(password: str) -> str:
    check_password_policy(password)
    return hasher.hash(password)


def audit(conn: psycopg.Connection, actor: str, action: str, **detail) -> None:
    """One audit row in the current workspace (the caller's transaction)."""
    conn.execute("INSERT INTO audit_log (actor, action, detail) VALUES (%s, %s, %s)",
                 (actor, action, psycopg.types.json.Jsonb(detail or None)))


def authenticate(conn: psycopg.Connection, email: str, password: str) -> dict:
    """The user row if email + password are right. Raises AuthError otherwise, *after*
    committing the failed-attempt count and the audit row (they must survive the error)."""
    user = conn.execute("SELECT * FROM auth_user_by_email(%s)", (email,)).fetchone()
    if user is None:
        hasher.verify(password, _DUMMY_HASH)
        raise AuthError
    user = dict(zip(("id", "workspace_id", "email", "password_hash", "role", "active",
                     "failed_logins", "locked_until"), user))
    now = datetime.now(UTC)
    with workspace_transaction(conn, user["workspace_id"]):
        if user["locked_until"] and user["locked_until"] > now:
            hasher.verify(password, _DUMMY_HASH)
            audit(conn, user["email"], "login_failed", reason="locked")
            ok = False
        elif not hasher.verify(password, user["password_hash"]) or not user["active"]:
            failed = user["failed_logins"] + 1
            locked = now + timedelta(minutes=LOCK_MINUTES) if failed >= MAX_FAILED_LOGINS else None
            conn.execute("UPDATE users SET failed_logins = %s, locked_until = %s WHERE id = %s",
                         (0 if locked else failed, locked, user["id"]))
            audit(conn, user["email"], "login_failed", attempt=failed, locked=bool(locked))
            ok = False
        else:
            conn.execute("UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = now()"
                         " WHERE id = %s", (user["id"],))
            audit(conn, user["email"], "login")
            ok = True
    if not ok:
        raise AuthError
    return user


def create_token(user: dict) -> str:
    now = datetime.now(UTC)
    claims = {"sub": str(user["id"]), "ws": str(user["workspace_id"]), "iat": now,
              "exp": now + timedelta(hours=TOKEN_HOURS)}
    return jwt.encode(claims, jwt_secret(), algorithm="HS256")


# ------------------------------------------------------------------------- API keys

def new_api_key() -> tuple[str, str, str]:
    """(key shown once, prefix kept for display, hash stored)."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    return key, key[:10], hash_api_key(key)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


# ------------------------------------------------------------- resolving the caller

FILE_LINK_MINUTES = 10


def create_file_token(who: "Principal", doc_name: str) -> str:
    """A link to one document's PDF that works without the Authorization header, so the
    browser's own PDF viewer can open it in a new tab (with #page=N). Short-lived, one
    document, and never accepted as a sign-in token (principal_from_token refuses 'doc')."""
    now = datetime.now(UTC)
    claims = {"sub": who.id, "ws": who.workspace_id, "kind": who.kind, "doc": doc_name, "iat": now,
              "exp": now + timedelta(minutes=FILE_LINK_MINUTES)}
    return jwt.encode(claims, jwt_secret(), algorithm="HS256")


def file_token_claims(conn: psycopg.Connection, token: str) -> dict:
    """The claims of a valid file link whose user or key is still active / not revoked."""
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"],
                            options={"require": ["exp", "sub", "ws", "doc", "kind"]})
        uuid.UUID(claims["sub"]), uuid.UUID(claims["ws"])
    except (jwt.PyJWTError, ValueError, TypeError, AttributeError):
        raise AuthError from None
    with workspace_transaction(conn, claims["ws"]):
        if claims["kind"] == "api_key":
            row = conn.execute("SELECT revoked_at IS NULL FROM api_keys WHERE id = %s", (claims["sub"],)).fetchone()
        else:
            row = conn.execute("SELECT active FROM users WHERE id = %s", (claims["sub"],)).fetchone()
    if row is None or not row[0]:
        raise AuthError
    return claims


def principal_from_token(conn: psycopg.Connection, token: str) -> Principal:
    try:
        claims = jwt.decode(token, jwt_secret(), algorithms=["HS256"], options={"require": ["exp", "sub", "ws"]})
        uuid.UUID(claims["sub"]), uuid.UUID(claims["ws"])   # a signed token is trusted, but stay defensive
        if "doc" in claims:   # a file link is not a sign-in
            raise ValueError
    except (jwt.PyJWTError, ValueError, TypeError, AttributeError):
        raise AuthError from None
    with workspace_transaction(conn, claims["ws"]):
        user = conn.execute("SELECT id, workspace_id, email, role, active FROM users WHERE id = %s",
                            (claims["sub"],)).fetchone()
    if user is None or not user[4]:
        raise AuthError
    return Principal(str(user[0]), str(user[1]), user[2], user[3], "user")


def principal_from_api_key(conn: psycopg.Connection, key: str) -> Principal:
    row = conn.execute("SELECT * FROM auth_api_key(%s)", (hash_api_key(key),)).fetchone()
    if row is None or row[3] is not None:   # unknown or revoked
        raise AuthError
    key_id, workspace_id, role = str(row[0]), str(row[1]), row[2]
    with workspace_transaction(conn, workspace_id):
        name = conn.execute("UPDATE api_keys SET last_used_at = now() WHERE id = %s RETURNING name",
                            (key_id,)).fetchone()[0]
    return Principal(key_id, workspace_id, f"key:{name}", role, "api_key")
