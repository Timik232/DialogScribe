"""Use only a disposable PostgreSQL database migrated to head with pgvector."""

import json
import os
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber.library_chat import retrieve
from gigaam_transcriber.library_filters import library_conditions
from gigaam_transcriber.library_index import refresh_index
from gigaam_transcriber.models import SavedTranscription, User


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("TEST_LIBRARY_POSTGRES_URL"), reason="requires disposable pgvector")
@pytest.mark.parametrize("both", [[0.8, 0.6], [0.12, 0.992774]])
async def test_pg_hybrid_search_and_revision_isolation(
    monkeypatch: pytest.MonkeyPatch, both: list[float],
) -> None:
    engine = create_async_engine(os.environ["TEST_LIBRARY_POSTGRES_URL"])
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setenv("LIBRARY_TEI_SOCKET", "/tmp/pytest-encoder.sock")
    monkeypatch.delenv("LIBRARY_RERANK_SOCKET", raising=False)
    monkeypatch.setenv("LIBRARY_EMBEDDING_MODEL", "pytest")
    owner, other = str(uuid4()), str(uuid4())
    query = "Закупками"
    records = [
        (owner, "На оборудование денег нет."),
        (owner, "Предыдущая закупка завершена."),
        (owner, "Закупки отложены из-за нехватки денег."),
        (other, "Закупками занимался чужой сотрудник."),
    ]

    async def embed(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/info":
            return httpx.Response(200, json={"model_id": "pytest"})
        inputs = json.loads(request.content)["inputs"]
        return httpx.Response(200, json=[
            (both if s == records[2][1] else [0, 1] if s == records[1][1] else [1, 0])
            + [0] * 1022 for s in inputs
        ])

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", embed)
    async with sessions() as db:
        if await db.scalar(text("SELECT EXISTS (SELECT FROM saved_transcriptions)")):
            await engine.dispose()
            pytest.fail("The indexer test needs an empty disposable database")
    try:
        async with sessions.begin() as db:
            for uid in (owner, other):
                db.add(User(id=uid, username=uid[:20], email=uid, password_hash=""))
            await db.flush()
            for uid, phrase in records:
                db.add(SavedTranscription(user_id=uid, title="План", full_text=phrase))
        await refresh_index(sessions)
        scope = library_conditions(owner, None, [], None, None)
        async with sessions() as db:
            count, found = await retrieve(db, scope, query, [])
            assert count == 3
            assert {p.excerpt for p in found} == {s for _, s in records[:3]}
            assert found[0].excerpt == records[2][1]  # RRF beats either single-channel hit.
            filtered = library_conditions(owner, "оборудование", [], None, None)
            assert [p.excerpt for p in (await retrieve(db, filtered, query, []))[1]] == [records[0][1]]
            await db.execute(text(
                "UPDATE saved_transcriptions SET full_text='Новая версия', revision=revision+1 "
                "WHERE id=:id"
            ), {"id": found[0].meeting_id})
            await db.commit()
            _, updated = await retrieve(db, scope, query, [])
            assert {p.excerpt for p in updated} == {s for _, s in records[:2]}
    finally:
        async with sessions.begin() as db:
            await db.execute(delete(User).where(User.id.in_([owner, other])))
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.skipif(not os.getenv("TEST_LIBRARY_POSTGRES_URL"), reason="requires disposable pgvector")
@pytest.mark.parametrize("scenario", ["overlap", "pending", "pool", "diversity", "ann", "broken"])
async def test_index_boundaries(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    engine = create_async_engine(
        os.environ["TEST_LIBRARY_POSTGRES_URL"], pool_size=1, max_overflow=0, pool_timeout=0.5,
    )
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    owner = str(uuid4())
    monkeypatch.setenv("LIBRARY_TEI_SOCKET", "/tmp/pytest-encoder.sock")
    monkeypatch.setenv("LIBRARY_EMBEDDING_MODEL", "test")
    monkeypatch.delenv("LIBRARY_RERANK_SOCKET", raising=False)
    calls = set()

    async def infer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if scenario == "pool":
            async with sessions() as probe:
                assert await probe.scalar(text("SELECT 1")) == 1
            calls.add(path)
        if path == "/info":
            return httpx.Response(200, json={"model_id": "test"})
        data = json.loads(request.content)
        if path == "/rerank":
            return httpx.Response(200, json=[
                {"index": i, "score": 1.0} for i in range(len(data["texts"]))
            ])
        vectors = []
        for s in data["inputs"]:
            if s == "broken":
                vectors.append([0.0])
            elif scenario == "ann" and "Фон" in s:
                vectors.append([0.8, 0.6] + [0.0] * 1022)
            else:
                vectors.append([1.0] + [0.0] * 1023)
        return httpx.Response(200, json=vectors)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", infer)
    async with sessions() as db:
        assert not await db.scalar(text("SELECT EXISTS (SELECT FROM saved_transcriptions)"))
    try:
        async with sessions.begin() as db:
            db.add(User(id=owner, username=owner[:20], email=owner, password_hash=""))
            await db.flush()
            phrase = "Бюджет смета расходы. " + "Фон. " * 240 + "Бюджет отменили."
            db.add(SavedTranscription(id="b", user_id=owner, title="План", full_text=phrase))
            if scenario in ("diversity", "ann"):
                db.add(SavedTranscription(id="a", user_id=owner, title="План",
                                          full_text="Бюджет смета расходы. " * 3500))
            if scenario == "broken":
                db.add(SavedTranscription(id="a", user_id=owner, title="План", full_text="broken"))
        await refresh_index(sessions)
        async with sessions() as db:
            assert await db.scalar(text("SELECT count(*) FROM library_chunks WHERE meeting_id='b'")) == 2
            if scenario == "pending":
                for i in range(20):
                    db.add(SavedTranscription(user_id=owner, title="План", full_text=f"Бюджет {i}"))
                await db.commit()
            if scenario == "pool":
                monkeypatch.setenv("LIBRARY_RERANK_SOCKET", "/tmp/pytest-bge.sock")
                calls.clear()
            elif scenario != "ann":
                monkeypatch.setenv("LIBRARY_EMBEDDING_MODEL", "offline")
            _, hits = await retrieve(
                db, library_conditions(owner, None, [], None, None),
                "Финансирование" if scenario == "ann" else "Бюджет смета расходы", [],
            )
            assert "b" in {p.meeting_id for p in hits}
            if scenario == "ann":
                assert {p.meeting_id for p in hits} == {"a", "b"}
            if scenario == "overlap":
                assert any("отменили" in p.excerpt for p in hits)
            if scenario == "pool":
                assert {"/embed", "/rerank"} <= calls
    finally:
        async with sessions.begin() as db:
            await db.execute(delete(User).where(User.id == owner))
        await engine.dispose()
