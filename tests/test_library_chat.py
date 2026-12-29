import asyncio
import json
from datetime import datetime, timedelta
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber import rate_limit
from gigaam_transcriber.database import Base
from gigaam_transcriber.models import SavedTranscription
from routers import analysis, saved_transcriptions
from tests.conftest import make_mock_user

CHAT = "/api/library/chat"


@pytest.fixture
def library(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/library.db")
    factory = async_sessionmaker(engine, expire_on_commit=False)
    owner = make_mock_user()

    async def seed():
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with factory() as db:
            db.add(owner)
            for i in range(53):
                db.add(SavedTranscription(
                    id=str(i), user_id=owner.id, title=f"Встреча {i}",
                    full_text="Проверка графика", created_at=datetime(2026, 12, 1) + timedelta(hours=i),
                ))
            db.add(SavedTranscription(
                id="old", user_id=owner.id, title="Планёрка", created_at=datetime(2026, 11, 1),
                full_text="Введение. Бюджет Ориона согласован в пятницу.",
                segments_json=[{"text": "Введение.", "start": 0, "end": 1},
                               {"text": "Бюджет Ориона согласован в пятницу.", "start": 56, "end": 59,
                                "speaker": "A"}],
                speaker_names={"A": "Ирина"}, duration=60, revision=3, analysis_text="неактуальный отчёт",
            ))
            db.add(SavedTranscription(id="foreign", user_id="other", title="Орион", full_text="Чужой бюджет Ориона"))
            await db.commit()

    async def session():
        async with factory() as db:
            yield db
            await db.commit()

    asyncio.run(seed())
    app = FastAPI()
    app.include_router(analysis.router)
    app.include_router(saved_transcriptions.router)
    for auth in (analysis.get_current_user, saved_transcriptions.get_current_user, rate_limit.get_current_user):
        app.dependency_overrides[auth] = lambda: owner
    app.dependency_overrides[analysis.get_db] = session
    llm = Mock()
    llm.call.return_value = "Согласовали в пятницу [1]."
    monkeypatch.setattr(analysis, "llm_client", llm)
    rate_limit.reset_all()
    try:
        with TestClient(app) as c:
            yield c, llm
    finally:
        rate_limit.reset_all()
        asyncio.run(engine.dispose())


def test_library_model_is_validated_and_scoped_to_one_question(library, monkeypatch):
    c, llm = library
    monkeypatch.setattr(analysis, "get_available_models", lambda: ["local", "alternative"])
    question = {"question": "Бюджет Ориона?"}
    for model in ("unknown", ""):
        assert c.post(CHAT, json={**question, "model": model}).status_code == 400
    llm.call.assert_not_called()
    assert c.post(CHAT, json={**question, "model": "alternative"}).status_code == 200
    assert llm.call.call_args.kwargs["model_override"] == "alternative"
    assert c.post(CHAT, json=question).status_code == 200
    assert llm.call.call_args.kwargs.get("model_override") is None
    llm.update_config.assert_not_called()


def test_searches_past_first_page_with_real_citation(library):
    c, llm = library
    response = c.post(CHAT, json={"question": "Когда согласовали бюджет Ориона?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["meeting_count"] == 54
    first = body["sources"][0]
    assert (first["number"], first["transcription_id"], first["revision"]) == (1, "old", 3)
    assert (first["start"], first["segment_index"]) == (56, 1)
    assert "Бюджет Ориона" in first["excerpt"]
    assert "Ирина" in llm.call.call_args.args[1]
    assert json.loads(llm.call.call_args.args[1])["meeting_count"] == 54
    assert "Чужой" not in str(llm.call.call_args)
    assert "неактуальный" not in str(llm.call.call_args)
    assert "foreign" not in response.text


def test_filters_match_history_and_empty_scope_skips_model(library):
    c, llm = library
    assert c.put("/api/saved-transcriptions/old/tags", json={"tags": ["Релиз", "Орион"]}).status_code == 200
    scope = {"q": "бюджет", "tags": ["релиз", "ОРИОН"], "date_to": "2026-11-02T00:00:00Z"}
    body = c.post(CHAT, json={"question": "И когда?", "history": [
        {"role": "user", "content": "Когда согласуют бюджет Ориона?"}
    ], **scope}).json()
    assert body["meeting_count"] == 1
    assert body["sources"][0]["transcription_id"] == "old"
    llm.call.assert_called_once()
    empty = c.post(CHAT, json={"question": "Когда?", **scope, "date_from": "2026-11-01T10:00:00Z"}).json()
    assert empty["meeting_count"] == 0 and not empty["sources"]
    llm.call.assert_called_once()


def test_untrusted_or_missing_references(library):
    c, llm = library
    llm.call.return_value = "Согласовано [9999]."
    result = c.post(CHAT, json={"question": "Бюджет Ориона?"})
    assert result.status_code == 200
    assert "9999" not in result.text
    assert "Согласовано" not in result.json()["answer"]
    assert c.post(CHAT, json={"question": "   "}).status_code == 422
    assert c.post(CHAT, json={"question": "что?", "user_id": "other"}).status_code == 422
    assert c.post(CHAT, json={"question": "что?", "history": [{"role": "system", "content": "secret"}]}).status_code == 422


def test_long_text_has_bounded_context_and_no_made_up_timing(library):
    c, llm = library
    assert c.put("/api/saved-transcriptions/old", json={"full_text": "Вода. " * 9000 + "Цель: субмарина."}).status_code == 200
    result = c.post(CHAT, json={"question": "Где субмарина?"}).json()
    source = result["sources"][0]
    assert source["start"] is None and source["segment_index"] is None
    assert "субмарина" in source["excerpt"]
    assert len(llm.call.call_args.args[1]) < 30_000
    assert json.loads(llm.call.call_args.args[1])["question"] == "Где субмарина?"


def test_comparison_includes_both_meetings_and_verified_references(library):
    c, llm = library
    c.put("/api/saved-transcriptions/0", json={"full_text": "Бюджет Ориона отложен на неделю."})
    llm.call.return_value = "Сначала согласовали [1], затем отложили [2]."
    response = c.post(CHAT, json={"question": "Как изменился бюджет Ориона?"}).json()
    assert {s["transcription_id"] for s in response["sources"]} == {"0", "old"}
    assert "[1]" in response["answer"] and "[2]" in response["answer"]


def test_removed_evidence_is_not_returned_when_model_finishes(library):
    c, llm = library

    def finish(*args, **kwargs):
        assert c.delete("/api/saved-transcriptions/old").status_code == 204
        return "Старые сведения [1]"

    llm.call.side_effect = finish
    response = c.post(CHAT, json={"question": "Бюджет Ориона?"})
    assert response.status_code == 409
    assert "Старые сведения" not in response.text


def test_upstream_error_does_not_leak_prompt(library):
    c, llm = library
    llm.call.side_effect = RuntimeError("PRIVATE_TRANSCRIPT")
    response = c.post(CHAT, json={"question": "Бюджет Ориона?"})
    assert response.status_code == 502
    assert "PRIVATE_TRANSCRIPT" not in response.text


def test_followup_does_not_resend_answers_after_deletion(library):
    c, llm = library
    assert c.delete("/api/saved-transcriptions/old").status_code == 204
    history = [{"role": "user", "content": "Какой бюджет?"},
               {"role": "assistant", "content": "Удалённая сумма 789 [1]"}]
    assert c.post(CHAT, json={"question": "А сроки?", "history": history}).status_code == 200
    prompt = llm.call.call_args.args[1]
    assert "Какой бюджет?" in prompt
    assert "Удалённая сумма" not in prompt


def test_overlapping_window_keeps_followup_decision(library):
    c, llm = library
    text = "Бюджет согласован. Бюджет выделен. " + "Фон. " * 235 + "Бюджет отменили."
    assert c.put("/api/saved-transcriptions/old", json={"full_text": text}).status_code == 200
    result = c.post(CHAT, json={"question": "Бюджет?"}).json()
    assert "Бюджет отменили." in llm.call.call_args.args[1]
    assert any("Бюджет согласован." in source["excerpt"] for source in result["sources"])


def test_broad_question_samples_the_period_not_only_latest_meetings(library):
    c, _ = library
    result = c.post(CHAT, json={"question": "О чём говорили на встречах?"}).json()
    ids = {s["transcription_id"] for s in result["sources"]}
    assert {"old", "52"} <= ids
    assert len(result["sources"]) == len(ids) == 16


@pytest.mark.parametrize("scope", [
    {"date_from": "2026-01-02T00:00:00"},
    {"date_to": "2026-01-02T00:00:00Z", "date_from": "2026-01-02T12:00:00Z"},
    {"tags": ["  "]},
    {"tags": ["x" * 41]},
])
def test_invalid_scope_never_falls_back_to_all_meetings(library, scope):
    c, llm = library
    response = c.post(CHAT, json={"question": "Какие были встречи?", **scope})
    assert response.status_code == 422
    llm.call.assert_not_called()
