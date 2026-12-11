"""Checkpointer factory (original sync behaviour; Step 2 switches to an async pool)."""

import psycopg
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

from app.config import Settings


def build_checkpointer(settings: Settings) -> BaseCheckpointSaver:
    """Return a PostgreSQL checkpointer, falling back to MemorySaver if unavailable."""
    try:
        url = settings.postgres_url
        if url is None:
            raise ValueError("DATABASE_URL is not set")
        conn = psycopg.connect(url, autocommit=True, row_factory=dict_row, connect_timeout=5)
        saver = PostgresSaver(conn)
        saver.setup()
        return saver
    except (ValueError, psycopg.Error) as exc:
        print(f"WARNING: PostgreSQL unavailable ({exc}); falling back to in-memory MemorySaver.")
        return MemorySaver()
