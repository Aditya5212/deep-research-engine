import asyncio

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from a2a_server.config import settings

_checkpointer: AsyncPostgresSaver | None = None
_pool: AsyncConnectionPool | None = None
_checkpointer_lock = asyncio.Lock()


async def get_checkpointer() -> AsyncPostgresSaver:
    """Return the singleton AsyncPostgresSaver, initializing it once."""
    global _checkpointer, _pool
    if _checkpointer is None:
        async with _checkpointer_lock:
            if _checkpointer is None:
                dsn = settings.db_url
                pool = AsyncConnectionPool(
                    conninfo=dsn,
                    max_size=10,
                    kwargs={"autocommit": True},
                    open=False,
                )
                await pool.open()
                saver = AsyncPostgresSaver(pool)
                await saver.setup()
                _pool = pool
                _checkpointer = saver
    return _checkpointer


async def close_checkpointer() -> None:
    """Close the connection pool. Call this on app shutdown."""
    global _checkpointer, _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
        _checkpointer = None
