from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber.database import Base
from gigaam_transcriber.models import SavedTranscription, User
from routers import saved_transcriptions as routes

ROOT = "/api/saved-transcriptions"
SUGGESTIONS = "/api/library/tags"
BODY = {"title": "Планёрка", "full_text": "Обсудили СМЕТУ на 100%", "duration": 12}


@pytest.fixture
def library(tmp_path: Path) -> Iterator[TestClient]:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/library.db")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(routes.router)

    async def create() -> None:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add_all(
                User(id=name, username=name, email=f"{name}@example.test", password_hash="dummy")
                for name in ("owner", "other")
            )
            await db.flush()
            db.add_all(
                SavedTranscription(
                    id=key, user_id=owner, title=BODY["title"], full_text=body, duration=12,
                    created_at=datetime(2026, 12, day, 9),
                )
                for key, owner, day, body in (
                    ("d", "owner", 20, BODY["full_text"]),
                    ("a", "owner", 20, BODY["full_text"]),
                    ("b", "owner", 20, BODY["full_text"]),
                    ("c", "owner", 20, BODY["full_text"]),
                    ("other", "other", 20, BODY["full_text"]),
                    ("end", "owner", 21, BODY["full_text"]),
                    ("no-percent", "owner", 20, "Обсудили смету на 100 руб."),
                )
            )
            await db.commit()
        async with engine.begin() as conn:
            # Rows written with SQLite's server default have no fractional suffix.
            await conn.execute(text("UPDATE saved_transcriptions SET created_at='2026-12-20 09:00:00' WHERE id='b'"))

    async def session():
        async with factory() as db:
            yield db

    def current_user() -> User:
        return User(id="owner")

    app.dependency_overrides[routes.get_db] = session
    app.dependency_overrides[routes.get_current_user] = current_user
    anyio.run(create)
    try:
        with TestClient(app) as client:
            yield client
    finally:
        anyio.run(engine.dispose)


def test_tags_are_private_and_replaced_without_editing_content(library: TestClient) -> None:
    created = library.post(ROOT, json={**BODY, "tags": ["  Ёж  ", "План"]})
    assert created.status_code == 201
    before = created.json()
    assert set(before["tags"]) == {"Ёж", "План"}
    path = f"{ROOT}/{before['id']}"
    assert library.get(path).json() == before
    share = library.post(path + "/share").json()
    assert "tags" not in library.get(f"/api/share/{share['share_id']}").json()

    assert library.put(path + "/tags", json={"tags": [" Личное "]}).json() == {"tags": ["Личное"]}
    after = library.get(path).json()
    assert (after["revision"], after["full_text"], after["tags"]) == (
        before["revision"], before["full_text"], ["Личное"],
    )
    assert library.get(path + "/versions").json() == []
    assert library.get(SUGGESTIONS).json() == {"tags": ["Личное"]}

    library.app.dependency_overrides[routes.get_current_user] = lambda: User(id="other")
    assert library.put(path + "/tags", json={"tags": []}).status_code == 404
    assert library.get(path).status_code == 404
    assert library.get(SUGGESTIONS).json() == {"tags": []}


@pytest.mark.parametrize("tags", [[" "], ["Проект", " проект "], ["x" * 41], [str(i) for i in range(21)]])
def test_rejects_invalid_tag_lists(library: TestClient, tags: list[str]) -> None:
    assert library.post(ROOT, json={**BODY, "tags": tags}).status_code == 422
    assert library.put(ROOT + "/a/tags", json={"tags": tags}).status_code == 422


def test_library_filters_apply_before_stable_paging(library: TestClient) -> None:
    for key in ("a", "b", "end", "no-percent"):
        assert library.put(f"{ROOT}/{key}/tags", json={"tags": ["Бюджет", "Ёж"]}).status_code == 200
    assert library.put(ROOT + "/d/tags", json={"tags": ["БЮДЖЕТ", "ЁЖ"]}).status_code == 200
    assert library.put(ROOT + "/c/tags", json={"tags": ["Бюджет"]}).status_code == 200
    library.app.dependency_overrides[routes.get_current_user] = lambda: User(id="other")
    assert library.put(ROOT + "/other/tags", json={"tags": ["БЮДЖЕТ", "ЁЖ"]}).status_code == 200
    library.app.dependency_overrides[routes.get_current_user] = lambda: User(id="owner")

    params = [
        ("q", "СМЕТУ на 100%"), ("tag", " бюджет "), ("tag", "ёж"),
        ("date_from", "2026-12-20T12:00:00+03:00"),
        ("date_to", "2026-12-21T09:00:00Z"), ("limit", "1"),
    ]
    for offset, (key, labels) in enumerate((
        ("a", {"Бюджет", "Ёж"}), ("d", {"БЮДЖЕТ", "ЁЖ"}), ("b", {"Бюджет", "Ёж"}),
    )):
        page = library.get(ROOT, params=[*params, ("offset", str(offset))]).json()
        assert page["total"] == 3
        assert [(row["id"], set(row["tags"])) for row in page["items"]] == [(key, labels)]
    assert library.get(ROOT, params={"q": "пЛАНЁРКА"}).json()["total"] == 6
    assert [tag.casefold() for tag in library.get(SUGGESTIONS).json()["tags"]] == ["бюджет", "ёж"]


@pytest.mark.parametrize("params", [
    {"date_from": "2026-12-20T09:00:00"},
    {"date_from": "2026-12-20"},
    {"date_from": "1766200000"},
    {"date_from": "invalid"},
    {"date_from": "2026-12-20T09:00:00Z", "date_to": "2026-12-20T12:00:00+03:00"},
    {"date_from": "2026-12-21T09:00:00Z", "date_to": "2026-12-20T09:00:00Z"},
])
def test_rejects_invalid_date_bounds(library: TestClient, params: dict[str, str]) -> None:
    assert library.get(ROOT, params=params).status_code == 422


def test_deleting_meeting_removes_tags_from_sqlite(tmp_path: Path, library: TestClient) -> None:
    assert library.put(ROOT + "/a/tags", json={"tags": ["Ёж"]}).status_code == 200
    assert library.delete(ROOT + "/a").status_code == 204
    # Suggestions alone would also hide any orphaned association.
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/library.db")

    async def count_tags() -> int | None:
        try:
            async with engine.connect() as conn:
                return await conn.scalar(text("SELECT count(*) FROM saved_transcription_tags"))
        finally:
            await engine.dispose()

    assert anyio.run(count_tags) == 0
