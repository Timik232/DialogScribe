from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber import checkpoints, jobs
from gigaam_transcriber.autoflow import run_autoflow
from gigaam_transcriber.data_models import TranscriptionResult, TranscriptionSegment
from gigaam_transcriber.database import Base
from gigaam_transcriber.models import SavedTranscription, TranscriptVersion, UserSettings
from routers import autoflow, settings, transcription
from routers import jobs as job_routes
from tests.conftest import make_mock_user


@pytest_asyncio.fixture
async def owner_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'owner.sqlite'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def get_db():
        async with factory() as db:
            yield db

    user = make_mock_user()
    app = FastAPI()
    app.include_router(settings.router)
    app.include_router(transcription.router)
    app.include_router(job_routes.router)
    app.dependency_overrides[settings.get_db] = get_db
    app.dependency_overrides[settings.get_current_user] = lambda: user
    app.dependency_overrides[transcription.get_current_user] = lambda: user
    app.dependency_overrides[job_routes.get_current_user] = lambda: user
    monkeypatch.setattr(transcription, "check_limit", AsyncMock())
    monkeypatch.setattr(transcription, "track_usage", AsyncMock())
    try:
        with TestClient(app) as client:
            yield client, user, factory
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_settings_and_preview_only_use_authenticated_owners_dictionary(owner_api):
    client, user, _ = owner_api
    path = "/api/settings/transcript"
    defaults = {"terms": [], "clean_fillers": False, "use_dictionary": True}
    assert client.get(path).json() == defaults
    body = {**defaults, "terms": [{"term": "  Яндекс  ", "aliases": [" яндыкс "]}]}
    response = client.put(path, json=body)
    expected = {**defaults, "terms": [{"term": "Яндекс", "aliases": ["яндыкс"]}]}
    assert response.status_code == 200
    assert response.json() == expected
    assert client.get(path).json() == expected

    segment = {"text": "Яндыкс", "start": 1.0, "end": 2.0, "speaker": "S1", "extra": 7}
    preview = {"segments": [segment], "clean_fillers": False, "use_dictionary": True}
    assert client.post(f"{path}/preview", json=preview).json() == {
        "segments": [{**segment, "text": "Яндекс"}],
    }

    user.id = "unrelated-user"
    assert client.get(path).json() == defaults
    assert client.post(f"{path}/preview", json=preview).json() == {"segments": [segment]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "terms",
    [
        [{"term": "private-marker", "aliases": ["  "]}],
        [{"term": "private-marker", "aliases": ["x" * 101]}],
        [{"term": "private-marker", "aliases": [str(i) for i in range(11)]}],
        [{"term": "private-marker", "aliases": []}] * 301,
        [{"term": "private-marker", "aliases": []}, {"term": "X", "aliases": ["PRIVATE-MARKER"]}],
    ],
)
async def test_invalid_dictionary_is_rejected_without_echoing_terms(owner_api, terms):
    client, _, _ = owner_api
    response = client.put(
        "/api/settings/transcript",
        json={
            "clean_fillers": False,
            "use_dictionary": True,
            "terms": terms,
        },
    )
    assert response.status_code == 422
    assert "private-marker" not in response.text.lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/api/transcribe", "/api/transcribe/microphone"])
async def test_rest_only_sends_changed_original_to_persistence(owner_api, monkeypatch, path):
    client, user, factory = owner_api
    async with factory() as db:
        db.add(
            UserSettings(
                user_id=user.id,
                transcript_options={
                    "clean_fillers": True,
                    "use_dictionary": True,
                    "terms": [{"term": "Яндекс", "aliases": ["яндыкс"]}],
                },
            )
        )
        await db.commit()
    raw = TranscriptionResult(
        text="Э, яндыкс!",
        segments=[TranscriptionSegment("Э, яндыкс!", 0, 3, speaker="A")],
        duration=3,
        language="ru",
        model_name="test",
        processing_time=0,
    )

    class Transcriber:
        def transcribe(self, **kwargs):
            return raw

    schedule = AsyncMock()
    client.app.state.transcriber = Transcriber()
    monkeypatch.setattr(transcription, "schedule_persist", schedule)
    response = client.post(
        path, files={"file": ("sample.wav", b"stub", "audio/wav")}, data={"clean_fillers": "false"}
    )
    assert response.status_code == 200
    public = response.json()
    assert public["text"] == "Э, Яндекс!"
    assert public["segments"] == [{"text": "Э, Яндекс!", "start": 0, "end": 3, "speaker": "A"}]
    assert "_original" not in public
    assert schedule.await_args.args[2] == {
        **public,
        "_original": {
            "full_text": raw.text,
            "segments_json": [{"text": raw.text, "start": 0, "end": 3, "speaker": "A"}],
            "speaker_names": {},
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "text", "revision"),
    [
        ({}, "Э, Яндекс!", 1),
        ({"clean_fillers": "false", "use_dictionary": "false"}, "Э, яндыкс!", 0),
    ],
)
async def test_job_public_result_and_saved_original_have_matching_revisions(
    owner_api,
    tmp_path,
    monkeypatch,
    override,
    text,
    revision,
):
    client, user, factory = owner_api
    async with factory() as db:
        db.add(
            UserSettings(
                user_id=user.id,
                transcript_options={
                    "terms": [{"term": "Яндекс", "aliases": ["яндыкс"]}],
                },
            )
        )
        await db.commit()
    monkeypatch.setattr(jobs, "async_session_factory", factory)
    monkeypatch.setattr(checkpoints, "async_session_factory", factory)
    monkeypatch.setattr(jobs, "JOB_STORE_DIR", tmp_path / "jobs")
    monkeypatch.setattr(job_routes, "check_limit", AsyncMock())
    monkeypatch.setattr("routers._persistence.generate_title", AsyncMock(return_value=None))

    raw = TranscriptionResult(
        text="Э, яндыкс!",
        segments=[TranscriptionSegment("Э, яндыкс!", 0, 3, speaker="A")],
        duration=3,
        language="ru",
        model_name="test",
        processing_time=0,
    )

    class Transcriber:
        def transcribe(self, **kwargs):
            return raw

    async def await_worker(job, transcriber):
        await (await jobs.launch_job(job, transcriber))

    monkeypatch.setattr(job_routes, "launch_job", await_worker)
    client.app.state.transcriber = Transcriber()
    response = client.post(
        "/api/jobs", files={"file": ("sample.wav", b"stub", "audio/wav")}, data=override
    )
    assert response.status_code == 202
    job = client.get(f"/api/jobs/{response.json()['id']}").json()
    assert job["status"] == "completed", job
    assert job["result"]["text"] == text
    assert job["result"]["revision"] == revision
    assert "_original" not in job["result"]
    assert "terms" not in job["result"]
    async with factory() as db:
        saved = await db.get(SavedTranscription, job["saved_transcription_id"])
        versions = (await db.scalars(select(TranscriptVersion))).all()
    assert saved.full_text == text
    assert saved.revision == revision
    assert [version.snapshot["full_text"] for version in versions] == (
        [raw.text] if revision else []
    )


@pytest.mark.asyncio
async def test_autoflow_analyzes_processed_text_and_persists_its_revision(owner_api, monkeypatch):
    _, user, factory = owner_api
    raw = TranscriptionResult(
        text="Ну, яндыкс.",
        segments=[TranscriptionSegment("Ну, яндыкс.", 0, 3, speaker="A")],
        duration=3,
        language="ru",
        model_name="test",
        processing_time=0,
    )

    class Transcriber:
        def transcribe(self, file_path, **kwargs):
            return raw

    summary = AsyncMock(return_value="summary artifact")
    monkeypatch.setattr("gigaam_transcriber.autoflow.generate_summary", summary)
    monkeypatch.setattr(autoflow, "async_session_factory", factory)
    async with factory() as db:
        db.add(
            UserSettings(
                user_id=user.id,
                transcript_options={
                    "use_dictionary": False,
                    "terms": [{"term": "Яндекс", "aliases": ["яндыкс"]}],
                },
            )
        )
        await db.commit()
        result = await run_autoflow(
            "stub.wav",
            "meeting",
            None,
            {"clean_fillers": True, "use_dictionary": True},
            Transcriber(),
            db=db,
            user_id=user.id,
            include_mindmap=False,
        )
    assert summary.await_args.args[0] == "Яндекс."
    assert result.transcription_result.segments[0].to_dict() == {
        "text": "Яндекс.",
        "start": 0,
        "end": 3,
        "speaker": "A",
    }
    saved = await autoflow._persist_autoflow_result(None, user.id, result, "test")
    async with factory() as db:
        original = await db.scalar(select(TranscriptVersion))
    assert saved.analysis_revision == saved.revision == 1
    assert saved.full_text == "Яндекс."
    assert saved.title.startswith("Autoflow ")
    assert "summary artifact" in saved.analysis_text
    assert original.snapshot["full_text"] == raw.text
