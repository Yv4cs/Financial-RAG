"""Add a user to an existing workspace, e.g. a viewer of the FinanceBench demo workspace for the
public demo. Operator only: uses the owner database connection (FINRAG_DB_URL). Inside a
workspace, its admins add users through POST /users instead.

    uv run python scripts/create_user.py --email demo@finrag.example --role viewer            # demo workspace
    uv run python scripts/create_user.py --email ana@acme.example --role member --workspace <uuid>

The password is read from FINRAG_NEW_USER_PASSWORD if set, otherwise asked for without echo.
It is never printed. At least 12 characters.
"""

import argparse
import getpass
import os

from finrag.auth import audit, hash_password
from finrag.db import DEMO_WORKSPACE, connect


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--email", required=True)
    ap.add_argument("--role", choices=("viewer", "member", "admin"), default="viewer")
    ap.add_argument("--workspace", default=DEMO_WORKSPACE, help="workspace id (default: the demo workspace)")
    args = ap.parse_args()
    password = os.environ.get("FINRAG_NEW_USER_PASSWORD") or getpass.getpass("Password (12+ characters): ")
    password_hash = hash_password(password)   # checks the password policy
    with connect(autocommit=True) as conn, conn.transaction():
        conn.execute("SELECT set_config('app.workspace_id', %s, true)", (args.workspace,))
        name = conn.execute("SELECT name FROM workspaces WHERE id = %s", (args.workspace,)).fetchone()
        if name is None:
            raise SystemExit(f"No workspace {args.workspace}")
        user = conn.execute("INSERT INTO users (email, password_hash, role) VALUES (%s, %s, %s) RETURNING id",
                            (args.email.strip().lower(), password_hash, args.role)).fetchone()[0]
        audit(conn, "operator", "user_created", email=args.email, role=args.role)
    print(f"{args.role} {args.email} ({user}) added to {name[0]!r}; they can sign in now.")


if __name__ == "__main__":
    main()
