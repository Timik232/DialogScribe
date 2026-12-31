import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy.exc import DBAPIError

from gigaam_transcriber.migration_connection import migration_connection


@pytest.mark.asyncio
async def test_waits_until_postgres_accepts_connections(monkeypatch):
    engine = Mock()
    engine.dialect.name = "postgresql"
    starting = Exception()
    starting.sqlstate = "57P03"
    connection = object()
    engine.connect = AsyncMock(side_effect=[
        ConnectionRefusedError(), DBAPIError(None, None, starting), connection,
    ])
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    assert await migration_connection(engine) is connection


@pytest.mark.asyncio
async def test_stalled_connection_is_bounded():
    engine = Mock()
    engine.dialect.name = "postgresql"
    engine.connect = asyncio.Event().wait
    with pytest.raises(TimeoutError, match="PostgreSQL not ready"):
        await migration_connection(engine, timeout=0.05)


@pytest.mark.asyncio
async def test_bad_credentials_fail_without_retry():
    engine = Mock()
    engine.dialect.name = "postgresql"
    denied = Exception()
    denied.sqlstate = "28P01"
    engine.connect = AsyncMock(side_effect=DBAPIError(None, None, denied))
    with pytest.raises(DBAPIError):
        await migration_connection(engine, timeout=0.1)
    engine.connect.assert_awaited_once()
