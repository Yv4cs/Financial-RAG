"""Create or update the database schema and the restricted app role finrag_app. Safe to run again.
Operator only: uses the owner connection (FINRAG_DB_URL). $0.

    uv run python scripts/init_db.py

In Docker (M8) the one-shot `setup` service runs this before the app starts, so the app
container itself never holds the owner password (the owner bypasses row-level security).
"""

from finrag.db import connect, init_schema


def main() -> None:
    with connect() as conn:
        init_schema(conn)
    print("Schema and the finrag_app role are ready.")


if __name__ == "__main__":
    main()
