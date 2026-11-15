"""Creates the dedicated test database (<your db>_test) next to the dev one and enables pgvector in it.
Usage: uv run python scripts/create_test_db.py
Prints the database NAME and a PowerShell line that derives TEST_DATABASE_URL from DATABASE_URL: no password is ever printed."""
import os
from urllib.parse import urlparse, urlunparse


def test_db_name(database_url: str) -> str:
    return urlparse(database_url).path.lstrip("/") + "_test"


def test_db_url(database_url: str) -> str:
    return urlunparse(urlparse(database_url)._replace(path="/" + test_db_name(database_url)))


def powershell_hint(database_url: str) -> str:
    """Same credentials, other database name, computed by the shell: the secret stays in the environment."""
    return f"$env:TEST_DATABASE_URL = $env:DATABASE_URL -replace '/[^/?]+$', '/{test_db_name(database_url)}'"


def main():
    import psycopg
    from dotenv import load_dotenv
    from psycopg import sql

    load_dotenv()
    dev = os.environ["DATABASE_URL"]
    name = test_db_name(dev)
    with psycopg.connect(urlunparse(urlparse(dev)._replace(path="/postgres")), autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    with psycopg.connect(test_db_url(dev), autocommit=True) as conn:  # the vector type must exist before any migration
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    print(f"test database ready: {name}")
    print(powershell_hint(dev))


if __name__ == "__main__":
    main()
