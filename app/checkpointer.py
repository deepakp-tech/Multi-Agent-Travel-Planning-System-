"""Async checkpointer: PostgreSQL via a connection pool, or in-memory as a loud fallback.

Pool settings required by langgraph-checkpoint-postgres:
- autocommit=True: setup() and checkpoint writes must not sit in an open transaction
- prepare_threshold=0: disable server-side prepared statements (they break behind
  poolers such as PgBouncer, which hosted Postgres providers often use)
- row_factory=dict_row: the saver reads rows by column name
"""

import logging
from contextlib import AsyncExitStack
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import Settings

logger = logging.getLogger(__name__)

Storage = Literal["postgres", "memory"]
POOL_OPEN_TIMEOUT_SECONDS = 10


async def open_checkpointer(
    stack: AsyncExitStack, settings: Settings
) -> tuple[BaseCheckpointSaver, Storage]:
    """Open a Postgres-backed checkpointer (closed by `stack`), or fall back to memory."""
    url = settings.postgres_url
    if url is None:
        logger.warning(
            "DATABASE_URL is not set: using IN-MEMORY checkpoints. "
            "Plans awaiting approval are lost on restart."
        )
        return InMemorySaver(), "memory"

    pool = AsyncConnectionPool(
        conninfo=url,
        min_size=1,
        max_size=10,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "connect_timeout": 5,
        },
    )
    try:
        await pool.open(wait=True, timeout=POOL_OPEN_TIMEOUT_SECONDS)
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
    except Exception as exc:
        await pool.close()
        # Log only the exception type: psycopg messages can include connection details.
        logger.warning(
            "PostgreSQL unreachable (%s): using IN-MEMORY checkpoints. "
            "Plans awaiting approval are lost on restart.",
            type(exc).__name__,
        )
        return InMemorySaver(), "memory"

    stack.push_async_callback(pool.close)
    logger.info("Checkpoints stored in PostgreSQL (pool min=1, max=10)")
    return saver, "postgres"
