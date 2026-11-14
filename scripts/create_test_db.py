"""Creates the dedicated test database (<your db>_test) next to the dev one, enables pgvector in it, prints its URL.
Usage: uv run python scripts/create_test_db.py   then   $env:TEST_DATABASE_URL="<printed url>" """
import os
from urllib.parse import urlparse, urlunparse

import psycopg
from dotenv import load_dotenv
from psycopg import sql

load_dotenv()
url = urlparse(os.environ["DATABASE_URL"])
name = url.path.lstrip("/") + "_test"
with psycopg.connect(urlunparse(url._replace(path="/postgres")), autocommit=True) as conn:
    if not conn.execute("SELECT 1 FROM pg_database WHERE datname=%s", (name,)).fetchone():
        conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
test_url = urlunparse(url._replace(path="/" + name))
with psycopg.connect(test_url, autocommit=True) as conn:  # connect() registers the vector type before any migration runs
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
print(test_url)
