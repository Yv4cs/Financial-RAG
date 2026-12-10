"""Create a workspace (one client team) and its first admin. Operator only: uses the owner
database connection (FINRAG_DB_URL).

    uv run python scripts/create_workspace.py --name "Acme Finance" --admin-email cfo@acme.example

The admin password is read from FINRAG_NEW_ADMIN_PASSWORD if set, otherwise asked for without
echo. It is never printed. At least 12 characters.
"""

import argparse
import getpass
import os

from finrag.db import connect
from finrag.workspaces import create_workspace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--admin-email", required=True)
    ap.add_argument("--daily-budget", type=float, default=1.0, help="Claude spend cap per UTC day, USD")
    args = ap.parse_args()
    password = os.environ.get("FINRAG_NEW_ADMIN_PASSWORD") or getpass.getpass("Admin password (12+ characters): ")
    with connect(autocommit=True) as conn:
        ws, user = create_workspace(conn, args.name, args.admin_email, password, args.daily_budget)
    print(f"Workspace {args.name!r} created: {ws}\nAdmin {args.admin_email} ({user}) can sign in now.")


if __name__ == "__main__":
    main()
