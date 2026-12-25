"""Connecting to TimescaleDB and creating the tables (Phase 6)."""

import os
from pathlib import Path

import psycopg

SCHEMA = Path(__file__).with_name("schema.sql")
# Local development default. Set DATABASE_URL to point somewhere else.
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/telemetry")


def connect(url: str = DATABASE_URL) -> psycopg.Connection:
    """Open a connection. Use it in a `with` block so it's closed (and committed) afterwards."""
    return psycopg.connect(url)


def init_schema(conn: psycopg.Connection) -> None:
    """Create the tables, hypertable and index if they don't exist yet."""
    conn.execute(SCHEMA.read_text())
    conn.commit()
