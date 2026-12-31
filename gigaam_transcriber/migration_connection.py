"""Wait for PostgreSQL startup without replaying migration statements."""

import asyncio
import errno
import logging

from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

logger = logging.getLogger("alembic.env")


async def _connect_postgres(engine: AsyncEngine) -> AsyncConnection:
    while True:
        try:
            return await asyncio.wait_for(engine.connect(), timeout=5)
        except DBAPIError as exc:
            if getattr(exc.orig, "sqlstate", None) != "57P03":  # cannot_connect_now
                raise
        except (ConnectionRefusedError, ConnectionResetError, asyncio.TimeoutError):
            pass
        except OSError as exc:
            if exc.errno not in (errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT):
                raise
        logger.warning("PostgreSQL not ready; retrying connection in 2 seconds")
        await asyncio.sleep(2)


async def migration_connection(engine: AsyncEngine, timeout: float = 120) -> AsyncConnection:
    if engine.dialect.name != "postgresql":
        return await engine.connect()
    try:
        return await asyncio.wait_for(_connect_postgres(engine), timeout=timeout)
    except asyncio.TimeoutError as exc:
        raise TimeoutError(f"PostgreSQL not ready after {timeout:g} seconds") from exc
