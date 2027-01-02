"""Persistence contract shared by Live, the history editor and the jobs API."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber.database import Base
from gigaam_transcriber.models import SavedTranscription, User
from routers import saved_transcriptions as routes

ROOT = "/api/saved-transcriptions"
TURNS = [
    {"text": "Первая", "speaker": "A", "start": 0, "end": 2},
    {"text": "Вторая", "speaker": "B", "start": 2, "end": 5},
]
MARKS = [{"start": 0, "end": None, "label": "Вопрос"}, {"start": 2, "end": 5, "label": "Важно"}]


@pytest.fixture
def editor(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/studio.db")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(routes.router)
    user = User(id="owner", username="owner", email="owner@example.test", password_hash="dummy")

    async def create():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add(user)
            db.add(SavedTranscription(
                id="old", title="Старая", user_id=user.id, full_text="Текст до правки",
                duration=5, segments_json=TURNS, analysis_text="Анализ до правки", share_id="public",
            ))
            await db.commit()

    async def session():
        async with factory() as db:
            yield db

    asyncio.run(create())
    app.dependency_overrides[routes.get_current_user] = lambda: user
    app.dependency_overrides[routes.get_db] = session
    monkeypatch.setattr(routes, "generate_title", AsyncMock(return_value="Встреча"))
    with TestClient(app) as client:
        yield client, factory
    asyncio.run(engine.dispose())


def test_legacy_rename_preserves_full_text_and_turns(editor: tuple[TestClient, async_sessionmaker]) -> None:
    c, _ = editor
    path = f"{ROOT}/old"
    original = c.get(path).json()

    response = c.put(path, json={"title": "Новое название", "revision": original["revision"]})

    assert response.status_code == 200, response.text
    saved = c.get(path).json()
    assert saved["title"] == "Новое название"
    assert saved["full_text"] == original["full_text"]
    assert saved["segments_json"] == original["segments_json"]
    assert saved["revision"] == original["revision"] + 1


def test_edits_are_consistent_versioned_and_private(editor):
    c, _ = editor
    path = f"{ROOT}/old"
    payload = {"segments": [dict(TURNS[0], text="Исправлено"), TURNS[1]],
               "speaker_names": {"A": "Анна"}, "revision": 0, "highlights": MARKS}
    response = c.put(path, json=payload)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved["full_text"] == "Исправлено Вторая"
    assert saved["revision"] == 1 and saved["has_original"] and saved["analysis_stale"]
    assert saved["highlights"] == MARKS
    assert c.put(path, json=payload).status_code == 409
    assert c.get(path).json() == saved
    assert c.get(path + "/versions/0").json()["full_text"] == "Текст до правки"
    assert [v["revision"] for v in c.get(path + "/versions").json()] == [0]
    shared = c.get("/api/share/public").json()
    assert shared["analysis_text"] is None
    assert shared["speaker_names"] == {"A": "Анна"}
    assert "highlights" not in shared and "Текст до правки" not in str(shared)
    c.app.dependency_overrides[routes.get_current_user] = lambda: User(id="other")
    for suffix in ("", "/versions", "/versions/0"):
        assert c.get(path + suffix).status_code == 404
    assert c.put(path, json=payload).status_code == 404


def test_live_markers_and_legacy_full_text_update(editor):
    c, _ = editor
    body = {"full_text": "Первая Вторая", "segments": TURNS, "duration": 5, "highlights": MARKS}
    response = c.post(ROOT, json=body)
    assert response.status_code == 201, response.text
    path = ROOT + "/" + response.json()["id"]
    assert c.get(path).json()["highlights"] == MARKS
    changed = c.put(path, json={"full_text": "Другой текст"}).json()
    assert changed["segments_json"] == []
    assert c.get(path + "/versions/0").json()["segments_json"] == TURNS
    assert c.delete(path).status_code == 204
    assert c.get(path + "/versions/0").status_code == 404


@pytest.mark.parametrize("change", [
    {"highlights": [{"start": -1}]},
    {"highlights": [{"start": 1, "end": 6}]},
    {"highlights": [{"start": 1, "end": 1}]},
    {"segments": [dict(TURNS[0], end=-1)]},
    {"segments": [dict(TURNS[0], text=" ")]},
    {"segments": []},
    {"segments": [TURNS[1], TURNS[0]]},
])
def test_reject_invalid_timeline(editor, change):
    c, _ = editor
    assert c.put(f"{ROOT}/old", json={"revision": 0, **change}).status_code == 422


def test_processed_job_keeps_raw_version(editor, monkeypatch):
    from routers import _persistence

    c, factory = editor
    monkeypatch.setattr(_persistence, "generate_title", AsyncMock(return_value="Встреча"))

    async def save():
        async with factory() as db:
            saved = await _persistence.persist_transcription_result(
                db, "owner", {"text": "Замена", "segments": [dict(TURNS[0], text="Замена")],
                              "duration": 5, "_original": {"full_text": "Первая", "segments_json": TURNS[:1]}},
                origin="job",
            )
            await db.commit()
            return saved.id

    path = ROOT + "/" + asyncio.run(save())
    assert c.get(path).json()["revision"] == 1
    assert c.get(path + "/versions/0").json()["full_text"] == "Первая"
    assert c.put(path, json={"revision": 1, "speaker_names": {"A": "Имя"}}).status_code == 200
    assert c.get(path + "/versions/1").json()["full_text"] == "Замена"


def test_export_replaces_speaker_labels_not_ordinary_text():
    from routers.exports import _result_from_dict

    text = "Анна: Анна проверит API"
    result = _result_from_dict(
        {"text": text, "segments": [dict(TURNS[0], text="Анна проверит API", speaker="Анна")]},
        {"Анна": "Ольга", "A": "Иван"},
    )
    assert result.text == "Ольга: Анна проверит API"
    assert result.segments[0].speaker == "Ольга"


def test_live_processing_preserves_markers_before_and_after_restore(editor):
    from routers import settings

    c, _ = editor
    c.app.include_router(settings.router)
    options = {"clean_fillers": True, "use_dictionary": True,
               "terms": [{"term": "Kubernetes", "aliases": ["кубер нетис"]}]}
    assert c.put("/api/settings/transcript", json=options).status_code == 200
    raw = "Э-э, обсудим кубер нетис."
    submitted = {"full_text": raw, "duration": 5, "highlights": MARKS, "segments": [dict(TURNS[0], text=raw)]}
    saved = c.post(ROOT, json=submitted).json()
    assert saved["full_text"] == "Обсудим Kubernetes."
    assert saved["segments_json"][0]["text"] == saved["full_text"]
    path = ROOT + "/" + saved["id"]
    original = c.get(path + "/versions/0").json()
    assert original["full_text"] == raw and original["highlights"] == MARKS
    restored = c.put(path, json={"segments": original["segments_json"], "revision": 1}).json()
    assert restored["full_text"] == raw and restored["highlights"] == MARKS
    bypass = c.post(ROOT, json={**submitted, "clean_fillers": False, "use_dictionary": False}).json()
    assert bypass["full_text"] == raw and not bypass["has_original"]


def test_bad_live_turn_cannot_crash_text_processing(editor):
    c, _ = editor
    bad = {"full_text": "hello", "duration": 5, "segments": [None], "clean_fillers": True}
    assert c.post(ROOT, json=bad).status_code == 422


def test_important_turns_and_corrected_names_in_analysis(editor, monkeypatch):
    c, _ = editor
    path = f"{ROOT}/old"
    assert c.put(path, json={"segments": TURNS, "speaker_names": {"A": "Анна"},
                             "highlights": [MARKS[0]], "revision": 0}).status_code == 200
    summary = AsyncMock(return_value="Итог")
    monkeypatch.setattr(routes, "_ensure_llm", lambda: None)
    monkeypatch.setattr(routes, "check_limit", AsyncMock())
    monkeypatch.setattr(routes, "track_usage", AsyncMock())
    monkeypatch.setattr(routes, "generate_summary", summary)
    monkeypatch.setattr(routes, "generate_mindmap_markdown", lambda *_: "")
    monkeypatch.setattr(routes, "extract_action_items", lambda *_: {})
    monkeypatch.setattr(routes, "generate_suggested_steps", lambda *_: {})
    assert c.post(path + "/analyze").status_code == 200
    text = summary.await_args.args[0]
    assert "[Важно] Анна: Первая" in text
    assert "[Важно] B: Вторая" not in text
    assert "Вопрос" not in text
    assert not c.get(path).json()["analysis_stale"]


def test_late_analysis_cannot_republish_removed_text(editor, monkeypatch):
    c, factory = editor

    async def finish_newer_analysis(*args):
        async with factory() as other:
            row = await other.get(SavedTranscription, "old")
            row.full_text = "отредактировано"
            row.revision = row.analysis_revision = 1
            row.analysis_text = "новая сводка"
            await other.commit()
        return "удалённые сведения"

    monkeypatch.setattr(routes, "_ensure_llm", lambda: None)
    monkeypatch.setattr(routes, "check_limit", AsyncMock())
    monkeypatch.setattr(routes, "track_usage", AsyncMock())
    monkeypatch.setattr(routes, "generate_summary", finish_newer_analysis)
    monkeypatch.setattr(routes, "generate_mindmap_markdown", lambda *_: "")
    monkeypatch.setattr(routes, "extract_action_items", lambda *_: {})
    monkeypatch.setattr(routes, "generate_suggested_steps", lambda *_: {})
    response = c.post(f"{ROOT}/old/analyze")
    assert c.get("/api/share/public").json()["analysis_text"] == "новая сводка"
    assert response.status_code == 409
