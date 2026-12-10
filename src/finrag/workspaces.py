"""Operator actions: create a workspace with its first admin. Runs with the owner connection
(finrag.db.connect), never from the web app: creating tenants is not something a tenant can do.
"""

import psycopg

from .auth import hash_password


def create_workspace(owner: psycopg.Connection, name: str, admin_email: str, admin_password: str,
                     daily_budget_usd: float = 1.0) -> tuple[str, str]:
    """Returns (workspace id, admin user id). One transaction: all or nothing. `owner` must be
    an autocommit connection (connect(autocommit=True)) so that transaction() is a real one."""
    password_hash = hash_password(admin_password)   # checks the policy before anything is written
    with owner.transaction():
        if owner.execute("SELECT 1 FROM auth_user_by_email(%s)", (admin_email,)).fetchone():
            raise ValueError(f"{admin_email} is already registered.")
        ws = owner.execute("INSERT INTO workspaces (name, daily_budget_usd) VALUES (%s, %s) RETURNING id",
                           (name, daily_budget_usd)).fetchone()[0]
        # Same transaction from here on: the new rows default to this workspace.
        owner.execute("SELECT set_config('app.workspace_id', %s, true)", (str(ws),))
        user = owner.execute("INSERT INTO users (email, password_hash, role) VALUES (%s, %s, 'admin') RETURNING id",
                             (admin_email.strip().lower(), password_hash)).fetchone()[0]
        owner.execute("INSERT INTO audit_log (actor, action, detail) VALUES ('operator', 'workspace_created', %s)",
                      (psycopg.types.json.Jsonb({"name": name, "admin": admin_email}),))
    return str(ws), str(user)
