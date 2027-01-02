"""Background transcription jobs API (docs/design/background-jobs.md).

Covers the mobile-disconnect contract:
- POST /api/jobs returns 202 + job id immediately, file lands in the job store
- the job runs to completion even though no client ever polls
- the result is auto-saved into saved_transcriptions
- GET /api/jobs/{id} exposes status/progress/result for polling
- DELETE cancels a queued/processing job
- users only see their own jobs; invalid params are rejected
"""

import asyncio
import io
import threading
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from gigaam_transcriber.usage import track_usage
from tests.conftest import make_mock_user


@pytest.fixture()
def job_env(tmp_path, monkeypatch):
    store = tmp_path / "jobs"
    monkeypatch.setenv("JOB_STORE_DIR", str(store))
    import gigaam_transcriber.jobs as jobs_module
    monkeypatch.setattr(jobs_module, "JOB_STORE_DIR", store)
    return store


def _mock_transcriber(text="job result text", duration=3.0):
    t = MagicMock()
    seg = SimpleNamespace(text=text, start=0.0, end=duration, speaker=None, confidence=None)
    t.transcribe.return_value = SimpleNamespace(
        segments=[seg], duration=duration, text=text, language="ru", metadata={}
    )
    return t


def _audio_file(filename="voice.wav", content=b"fake audio"):
    return ("file", (filename, io.BytesIO(content), "audio/wav"))


@pytest.fixture()
def job_app(job_env):
    mock_transcriber = _mock_transcriber()
    with (
        patch("api.GigaAMTranscriber", return_value=mock_transcriber),
        patch("routers.jobs.check_limit"),
        patch("gigaam_transcriber.usage.track_usage"),
        patch("routers._persistence.generate_title", return_value=None),
    ):
        from api import app
        from gigaam_transcriber.database import Base, async_session_factory, engine

        async def _create_tables():
            async with engine.begin() as conn:
                await conn.run_sync(Base.metadata.create_all)
            async with async_session_factory() as db:
                user = make_mock_user()
                if await db.get(type(user), user.id) is None:
                    db.add(user)
                    await db.commit()

        asyncio.run(_create_tables())

        # Key the override by the router-held function object — see the
        # note in tests/test_transcription_autosave.py about importlib.reload
        # in earlier suites desynchronizing conftest's auth import.
        import routers.jobs as rj

        auth_key = rj.get_current_user
        app.dependency_overrides[auth_key] = lambda: make_mock_user()
        try:
            yield app, mock_transcriber
        finally:
            app.dependency_overrides.pop(auth_key, None)


@pytest.fixture()
def client(job_app):
    app, mock_transcriber = job_app
    with TestClient(app) as c:
        yield c, mock_transcriber, app


async def _seed_job(path, status):
    from gigaam_transcriber.database import async_session_factory
    from gigaam_transcriber.models import TranscriptionJob

    job = TranscriptionJob(
        user_id=make_mock_user().id,
        status=status,
        stage="transcribing" if status == "processing" else "upload",
        input_path=str(path),
        input_filename=path.name,
    )
    async with async_session_factory() as db:
        db.add(job)
        await db.commit()
    return job.id


def _wait_terminal(client, job_id, timeout=5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = client.get(f"/api/jobs/{job_id}").json()
        if last and last.get("status") in ("completed", "failed", "cancelled"):
            return last
        time.sleep(0.02)
    assert last, "job status never became queryable"
    return last


class TestJobsApi:
    def test_completion_is_not_published_while_input_cleanup_is_pending(self, client, job_env, monkeypatch):
        from gigaam_transcriber import jobs

        c, _, _ = client
        entered, release = threading.Event(), threading.Event()
        cleanup = jobs._cleanup_terminal_job

        async def hold_cleanup(job):
            if job.status == "completed" and job.input_filename == "delayed-cleanup.wav":
                entered.set()
                assert await asyncio.to_thread(release.wait, 5)
            await cleanup(job)

        monkeypatch.setattr(jobs, "_cleanup_terminal_job", hold_cleanup)
        job_id = c.post("/api/jobs", files=[_audio_file("delayed-cleanup.wav")]).json()["id"]
        try:
            assert entered.wait(5)
            assert (job_env / f"{job_id}.wav").exists()
            status = c.get(f"/api/jobs/{job_id}").json()
            assert status["status"] == "processing" and status["stage"] == "saving"
            assert status["result"] is None and status["finished_at"] is None
        finally:
            release.set()
        final = _wait_terminal(c, job_id)
        assert final["status"] == "completed" and final["result"]["text"]
        assert not (job_env / f"{job_id}.wav").exists()

    def test_startup_recovers_queued_and_processing_jobs_with_input(self, job_app, job_env):
        app, transcriber = job_app
        job_env.mkdir()
        queued = job_env / "queued.wav"
        interrupted = job_env / "processing.wav"
        legacy = job_env.parent / "legacy-upload.wav"
        for path in (queued, interrupted, legacy):
            path.write_bytes(b"audio")
        queued_id = asyncio.run(_seed_job(queued, "queued"))
        processing_id = asyncio.run(_seed_job(interrupted, "processing"))
        missing_id = asyncio.run(_seed_job(job_env / "missing.wav", "processing"))
        legacy_id = asyncio.run(_seed_job(legacy, "queued"))

        with TestClient(app) as c:
            for job_id in (queued_id, processing_id):
                final = _wait_terminal(c, job_id)
                assert final["status"] == "completed", final
                assert final["saved_transcription_id"]
            for job_id in (missing_id, legacy_id):
                unavailable = _wait_terminal(c, job_id)
                assert unavailable["status"] == "failed"
                assert unavailable["retryable"] is False
        assert sorted(call.kwargs["input_path"] for call in transcriber.transcribe.call_args_list) == [
            str(interrupted), str(queued)
        ]
        assert not queued.exists() and not interrupted.exists()
        assert legacy.read_bytes() == b"audio"

    def test_asr_failure_retries_under_same_id_for_owner_only(self, client, job_env):
        import routers.jobs as routes
        from gigaam_transcriber.exceptions import ASRError

        c, transcriber, app = client
        result = transcriber.transcribe.return_value
        public = {
            "parts_done": 2, "parts_total": 3, "effective_mode": "hybrid",
            "speaker_count": 4, "warning": "fallback",
        }

        def fail_with_progress(**kwargs):
            checkpoint = kwargs["checkpoint"]
            checkpoint.restore()
            checkpoint.public.update(public)
            checkpoint.begin({"kind": "test", "layout": []}, 3)
            asyncio.run(checkpoint.record(0, "private text"))
            asyncio.run(checkpoint.record(1, "more private text"))
            raise ASRError("upstream unavailable")

        transcriber.transcribe.side_effect = fail_with_progress
        job_id = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
        failed = _wait_terminal(c, job_id)
        assert failed["status"] == "failed"
        assert failed["retryable"] is True
        assert failed["result"] is None
        assert {key: failed[key] for key in public} == public
        assert (job_env / f"{job_id}.wav").exists()

        retry_url = f"/api/jobs/{job_id}/retry"
        other = make_mock_user()
        other.id = "not-the-job-owner"
        owner_override = app.dependency_overrides[routes.get_current_user]
        app.dependency_overrides[routes.get_current_user] = lambda: other
        try:
            assert c.post(retry_url).status_code == 404
        finally:
            app.dependency_overrides[routes.get_current_user] = owner_override

        entered = threading.Event()
        release = threading.Event()

        def finish_retry(**kwargs):
            checkpoint = kwargs["checkpoint"]
            checkpoint.restore()
            assert checkpoint.texts == {0: "private text", 1: "more private text"}
            entered.set()
            assert release.wait(5)
            asyncio.run(checkpoint.record(2, "last part"))
            return result

        transcriber.transcribe.side_effect = finish_retry
        try:
            retry = c.post(retry_url)
            assert retry.status_code == 202, retry.text
            assert retry.json()["id"] == job_id
            assert entered.wait(5)
            assert c.post(retry_url).status_code == 409
        finally:
            release.set()
        final = _wait_terminal(c, job_id)
        assert final["status"] == "completed"
        assert final["retryable"] is False
        assert final["parts_done"] == final["result"]["parts_done"] == 3
        assert final["warning"] == final["result"]["warning"] == "fallback"
        assert transcriber.transcribe.call_count == 2

    def test_periodic_cleanup_expires_failed_input_without_touching_recent_failure(
        self, job_app, job_env, monkeypatch
    ):
        from sqlalchemy import select, update

        from gigaam_transcriber import jobs
        from gigaam_transcriber.database import async_session_factory
        from gigaam_transcriber.exceptions import ASRError
        from gigaam_transcriber.models import TranscriptionCheckpoint, TranscriptionJob

        app, transcriber = job_app
        def fail_after_checkpoint(**kwargs):
            checkpoint = kwargs["checkpoint"]
            checkpoint.begin({"kind": "test", "layout": []}, 1)
            raise ASRError("upstream unavailable")

        transcriber.transcribe.side_effect = fail_after_checkpoint
        monkeypatch.setattr(jobs, "_CLEANUP_INTERVAL_SECONDS", 0.02, raising=False)

        async def has_checkpoint(job_id):
            async with async_session_factory() as db:
                return await db.scalar(
                    select(TranscriptionCheckpoint.job_id).where(
                        TranscriptionCheckpoint.job_id == job_id
                    )
                ) is not None

        async def age_failure(job_id):
            async with async_session_factory() as db:
                await db.execute(
                    update(TranscriptionJob)
                    .where(TranscriptionJob.id == job_id)
                    .values(finished_at=datetime.utcnow() - timedelta(hours=25))
                )
                await db.commit()

        with TestClient(app) as c:
            expired_id = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
            recent_id = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
            for job_id in (expired_id, recent_id):
                assert _wait_terminal(c, job_id)["retryable"] is True
            c.portal.call(age_failure, expired_id)
            assert c.post(f"/api/jobs/{expired_id}/retry").status_code == 409
            path = job_env / f"{expired_id}.wav"
            deadline = time.monotonic() + 5
            while (path.exists() or c.portal.call(has_checkpoint, expired_id)) and time.monotonic() < deadline:
                time.sleep(0.02)
            assert not path.exists()
            assert not c.portal.call(has_checkpoint, expired_id)
            assert c.portal.call(has_checkpoint, recent_id)
            assert (job_env / f"{recent_id}.wav").is_file()
            assert not c.get(f"/api/jobs/{expired_id}").json()["retryable"]

    def test_waiting_job_stays_queued_and_can_be_cancelled(self, job_app, monkeypatch):
        from gigaam_transcriber import jobs

        app, transcriber = job_app
        monkeypatch.setattr(jobs, "_MAX_CONCURRENT_JOBS", 1)
        entered = threading.Event()
        release = threading.Event()

        def block(**kwargs):
            entered.set()
            assert release.wait(5)
            return transcriber.transcribe.return_value

        transcriber.transcribe.side_effect = block
        with TestClient(app) as c:
            first = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
            try:
                assert entered.wait(5)
                second = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
                assert c.get(f"/api/jobs/{second}").json()["status"] == "queued"
                assert c.get(f"/api/jobs/{second}").json()["stage"] == "queued"
                assert c.delete(f"/api/jobs/{second}").json()["status"] == "cancelled"
            finally:
                release.set()
            assert _wait_terminal(c, first)["status"] == "completed"
        assert transcriber.transcribe.call_count == 1

    def test_failed_registration_does_not_leave_audio(self, client, job_env):
        c, _, _ = client
        with patch("routers.jobs.create_job", side_effect=RuntimeError("db unavailable")):
            with pytest.raises(RuntimeError, match="db unavailable"):
                c.post("/api/jobs", files=[_audio_file()])
        assert not list(job_env.iterdir())

    def test_cancel_during_title_rolls_back_history(self, client):
        from gigaam_transcriber import jobs

        c, _, _ = client
        entered = threading.Event()
        release = threading.Event()

        async def title(text):
            entered.set()
            await asyncio.to_thread(release.wait, 5)
            return "cancelled title"

        with patch("routers._persistence.generate_title", title), \
                patch("gigaam_transcriber.usage.track_usage") as usage:
            before = c.get("/api/saved-transcriptions").json()
            job_id = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
            try:
                assert entered.wait(5)
                task = jobs._task_registry[job_id]
                assert c.delete(f"/api/jobs/{job_id}").json()["status"] == "cancelled"
            finally:
                release.set()
            c.portal.call(asyncio.shield, task)
            assert task.done()
            assert c.get("/api/saved-transcriptions").json() == before
            usage.assert_not_called()

    def test_cancel_during_inference_discards_late_result(self, client, job_env):
        c, transcriber, _ = client
        entered = threading.Event()
        release = threading.Event()

        def blocked(**kwargs):
            checkpoint = kwargs["checkpoint"]
            checkpoint.begin({"kind": "test", "layout": []}, 1)
            entered.set()
            assert release.wait(5)
            checkpoint.stage("transcribing", 0.7)
            return _mock_transcriber().transcribe.return_value

        transcriber.transcribe.side_effect = blocked
        from gigaam_transcriber import jobs

        with patch("routers._persistence.persist_transcription_result") as save, \
                patch("gigaam_transcriber.usage.track_usage") as usage:
            job_id = c.post("/api/jobs", files=[_audio_file()]).json()["id"]
            try:
                assert entered.wait(5)
                task = jobs._task_registry[job_id]
                assert c.delete(f"/api/jobs/{job_id}").json()["status"] == "cancelled"
                assert (job_env / f"{job_id}.wav").is_file()
            finally:
                release.set()
            c.portal.call(asyncio.shield, task)
            assert task.done()
            assert not (job_env / f"{job_id}.wav").exists()
            save.assert_not_called()
            usage.assert_not_called()

    def test_submit_and_complete(self, client):
        c, mock_t, app = client

        resp = c.post("/api/jobs", files=[_audio_file("voice.wav")])
        assert resp.status_code == 202, resp.text
        job = resp.json()
        assert job["status"] in ("queued", "processing")
        assert job["id"]

        final = _wait_terminal(c, job["id"])
        assert final["status"] == "completed", final
        assert final["result"]["text"] == "job result text"
        assert final["result"]["synthetic_whole_file"] is True
        assert final["saved_transcription_id"]

        # auto-saved into history
        saved = c.get("/api/saved-transcriptions").json()
        items = saved["items"] if isinstance(saved, dict) else saved
        assert any(item["id"] == final["saved_transcription_id"] for item in items)

    def test_blank_result_completes_without_history(self, client, job_env):
        c, transcriber, _ = client
        transcriber.transcribe.return_value = _mock_transcriber(text="  ").transcribe.return_value
        response = c.post("/api/jobs", files=[_audio_file()])
        assert response.status_code == 202
        job_id = response.json()["id"]

        final = _wait_terminal(c, job_id)
        assert final["status"] == "completed", final
        assert not final["result"]["text"].strip()
        assert final["saved_transcription_id"] is None
        assert final["retryable"] is False
        assert not (job_env / f"{job_id}.wav").exists()

    def test_completion_and_usage_survive_lost_commit_ack(self, client, monkeypatch):
        from sqlalchemy import select
        from sqlalchemy.exc import OperationalError
        from sqlalchemy.ext.asyncio import AsyncSession

        from gigaam_transcriber.database import async_session_factory
        from gigaam_transcriber.models import SavedTranscription, UsageEvent

        c, _, _ = client
        commit = AsyncSession.commit

        async def commit_then_disconnect(db: AsyncSession) -> None:
            await commit(db)
            if any(isinstance(obj, SavedTranscription) for obj in db.identity_map.values()):
                raise OperationalError("private query", {}, OSError("commit acknowledgement lost"))

        async def usage_by_id() -> dict[str, str]:
            async with async_session_factory() as db:
                rows = await db.scalars(select(UsageEvent).where(UsageEvent.user_id == make_mock_user().id))
                return {row.id: row.event_type for row in rows}

        before = c.portal.call(usage_by_id)
        monkeypatch.setattr(AsyncSession, "commit", commit_then_disconnect)
        monkeypatch.setattr("gigaam_transcriber.usage.track_usage", track_usage)

        response = c.post("/api/jobs", files=[_audio_file()])
        assert response.status_code == 202
        job_id = response.json()["id"]
        final = _wait_terminal(c, job_id)
        assert final["status"] == "completed", final
        assert final["saved_transcription_id"]
        assert c.post(f"/api/jobs/{job_id}/retry").status_code == 409
        after = c.portal.call(usage_by_id)
        assert sorted(event for key, event in after.items() if key not in before) == [
            "file_upload", "transcription_minutes",
        ]

    def test_input_file_lands_in_store_and_is_removed(self, client, job_env):
        c, mock_t, app = client
        resp = c.post("/api/jobs", files=[_audio_file("meeting.wav")])
        job = resp.json()
        files = list(job_env.glob("*"))
        assert any(f.name.startswith(job["id"]) for f in files)
        assert job_env is not None
        final = _wait_terminal(c, job["id"])
        assert final["status"] == "completed"
        assert not any(f.name.startswith(job["id"]) for f in job_env.glob("*"))

    def test_list_and_poll_shape(self, client):
        c, _, _ = client
        resp = c.post("/api/jobs", files=[_audio_file("a.wav")])
        job_id = resp.json()["id"]
        _wait_terminal(c, job_id)

        listing = c.get("/api/jobs").json()
        assert any(j["id"] == job_id for j in listing)
        one = c.get(f"/api/jobs/{job_id}").json()
        for key in ("id", "status", "stage", "progress", "created_at"):
            assert key in one

    def test_cancel_queued_job(self, client):
        c, _, _ = client
        release = threading.Event()

        t = _mock_transcriber()
        # make transcribe block so the job stays processing
        def slow_transcribe(**kwargs):
            release.wait(5)
            return SimpleNamespace(
                segments=[SimpleNamespace(text="x", start=0.0, end=1.0, speaker=None, confidence=None)],
                duration=1.0,
                text="x",
                language="ru",
            )

        t.transcribe = slow_transcribe
        # swap the app-level transcriber used by launch_job
        from api import app as live_app
        live_app.state.transcriber = t

        resp = c.post("/api/jobs", files=[_audio_file("cancel-me.wav")])
        job_id = resp.json()["id"]
        # wait until processing
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            st = c.get(f"/api/jobs/{job_id}").json()
            if st["status"] == "processing":
                break
            time.sleep(0.02)
        assert st["status"] == "processing"

        cancel = c.delete(f"/api/jobs/{job_id}")
        assert cancel.status_code == 200
        release.set()
        final = _wait_terminal(c, job_id)
        assert final["status"] == "cancelled"

    def test_validation(self, client):
        c, _, _ = client
        # bad diarization
        resp = c.post(
            "/api/jobs",
            files=[_audio_file()],
            data={"diarization_mode": "nonsense"},
        )
        assert resp.status_code == 400
        # bad extension
        resp = c.post("/api/jobs", files=[_audio_file("virus.exe")])
        assert resp.status_code == 400
        # traversal filename
        resp = c.post("/api/jobs", files=[_audio_file("../evil.wav")])
        assert resp.status_code == 400

    def test_diarization_mode_is_mapped_for_transcriber(self, client):
        """Regression: фронтенд-словарь {simple, advanced} должен доходить до
        transcribe() как внутренний DiarizationMode, а не падать на
        EmptyAudioError (неизвестный режим молча давал [] сегментов).
        """
        c, mock_t, _ = client

        cases = [
            ("simple", "hybrid"),
            ("advanced", "pyannote"),
            ("pyannote", "pyannote"),
            ("segments", "segments"),
        ]
        modes = []
        for frontend_mode, expected in cases:
            resp = c.post(
                "/api/jobs",
                files=[_audio_file(f"dio-{frontend_mode}.wav")],
                data={"diarization_mode": frontend_mode},
            )
            assert resp.status_code == 202, resp.text
            # ждём завершения до следующей отправки: семафор джобов по
            # умолчанию пропускает 2 параллельно, и на слабом CI три
            # одновременных не укладываются в таймаут _wait_terminal
            final = _wait_terminal(c, resp.json()["id"])
            assert final["status"] == "completed", final
            assert final["result"]["synthetic_whole_file"] is False
            job_modes = [call.kwargs["diarization"] for call in mock_t.transcribe.call_args_list]
            assert job_modes == [expected], (frontend_mode, job_modes)
            modes.append(job_modes[0])
            mock_t.transcribe.reset_mock()

        assert modes == [expected for _, expected in cases]

    def test_phrase_mode_fallback_reports_whole_file_result(self, client):
        c, mock_transcriber, _ = client
        mock_transcriber.transcribe.return_value.metadata["synthetic_whole_file"] = True
        response = c.post(
            "/api/jobs",
            files=[_audio_file()],
            data={"diarization_mode": "segments"},
        )

        assert response.status_code == 202
        final = _wait_terminal(c, response.json()["id"])
        assert final["status"] == "completed"
        assert final["result"]["synthetic_whole_file"] is True

    def test_foreign_job_404(self, client):
        c, _, _ = client
        resp = c.get("/api/jobs/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404

    def test_failure_marks_job_failed(self, client):
        c, mock_t, _ = client
        mock_t.transcribe.side_effect = RuntimeError("asr down")

        resp = c.post("/api/jobs", files=[_audio_file("bad.wav")])
        job_id = resp.json()["id"]
        final = _wait_terminal(c, job_id)
        assert final["status"] == "failed"
        assert "asr down" in final["error"]
        # input removed on failure too
        assert not any(f.name.startswith(job_id) for f in job_env_dir(c).glob("*"))


def job_env_dir(client):
    import gigaam_transcriber.jobs as jobs_module
    return jobs_module.JOB_STORE_DIR


@pytest.mark.parametrize("failure", ["asr", "storage", "final_save"])
def test_http_retry_restores_real_wav_parts(job_app, job_env, monkeypatch, failure):
    """Keep the database and input across two independent API lifespans."""
    from pathlib import Path
    from unittest.mock import AsyncMock, Mock

    from sqlalchemy import select
    from sqlalchemy.exc import OperationalError

    from gigaam_transcriber.checkpoints import JobCheckpoint
    from gigaam_transcriber.data_models import SpeakerSegment
    from gigaam_transcriber.database import async_session_factory
    from gigaam_transcriber.exceptions import ASRError
    from gigaam_transcriber.litellm_client import LiteLLMASRClient
    from gigaam_transcriber.models import SavedTranscription, TranscriptionCheckpoint, UsageEvent
    from gigaam_transcriber.transcriber import GigaAMTranscriber
    from routers import _persistence

    app, worker = job_app
    wav = (Path(__file__).parent / "fixtures" / "vad_speech_4s.wav").read_bytes()
    turns = Mock(return_value=[SpeakerSegment(0, 2, "A"), SpeakerSegment(2, 4, "B")])
    post = AsyncMock(side_effect=["первая", ASRError("offline") if failure == "asr" else "вторая", "вторая"])
    expected_parts = 2 if failure == "final_save" else 1
    if failure == "storage":
        store = JobCheckpoint._store

        async def fail_once(self, part, payload):
            if part == 1 and post.await_count == 2:
                raise OperationalError("private query", {}, OSError("offline"))
            await store(self, part, payload)

        monkeypatch.setattr(JobCheckpoint, "_store", fail_once)
    if failure == "final_save":
        insert = _persistence.insert_transcript

        async def fail_final_insert_once(db, obj, original=None):
            await insert(db, obj, original)
            monkeypatch.setattr(_persistence, "insert_transcript", insert)
            raise OperationalError("private query", {}, OSError("history storage unavailable"))

        monkeypatch.setattr(_persistence, "insert_transcript", fail_final_insert_once)
        monkeypatch.setattr("gigaam_transcriber.usage.track_usage", track_usage)
    monkeypatch.setattr(GigaAMTranscriber, "_get_speaker_segments", turns)
    monkeypatch.setattr(LiteLLMASRClient, "_post_transcription", post)

    async def persisted():
        async with async_session_factory() as db:
            user_id = make_mock_user().id
            history = await db.scalars(select(SavedTranscription.id).where(SavedTranscription.user_id == user_id))
            usage = await db.scalars(select(UsageEvent).where(UsageEvent.user_id == user_id))
            return set(history), {item.id: (item.event_type, item.value) for item in usage}

    before_history, before_usage = asyncio.run(persisted())
    with TestClient(app) as c:
        worker.transcribe.side_effect = GigaAMTranscriber(hf_token="test").transcribe
        response = c.post("/api/jobs", files=[_audio_file(content=wav)], data={"diarization_mode": "advanced"})
        assert response.status_code == 202
        job_id = response.json()["id"]
        failed = _wait_terminal(c, job_id)
        assert failed["status"] == "failed", failed
        assert "private query" not in failed["error"]
        assert failed["retryable"] and failed["parts_done"] == expected_parts
        assert failed["parts_total"] == 2 and failed["result"] is None
        assert (job_env / f"{job_id}.wav").read_bytes() == wav
        assert c.portal.call(persisted) == (before_history, before_usage)

    with TestClient(app) as c:
        worker.transcribe.side_effect = GigaAMTranscriber(hf_token="test").transcribe
        assert c.post(f"/api/jobs/{job_id}/retry").status_code == 202
        final = _wait_terminal(c, job_id)
        assert final["status"] == "completed", final
        assert final["parts_done"] == 2 and final["effective_mode"] == "pyannote"
        assert final["result"]["text"] == "первая вторая"
        assert final["saved_transcription_id"]
        assert c.post(f"/api/jobs/{job_id}/retry").status_code == 409

    after_history, after_usage = asyncio.run(persisted())
    assert after_history - before_history == {final["saved_transcription_id"]}
    if failure == "final_save":
        new_usage = sorted(value for key, value in after_usage.items() if key not in before_usage)
        assert [event for event, _ in new_usage] == ["file_upload", "transcription_minutes"]
        assert new_usage[0][1] == 1
        assert new_usage[1][1] == pytest.approx(final["result"]["duration"] / 60)

    async def remaining():
        async with async_session_factory() as db:
            return await db.scalar(select(TranscriptionCheckpoint).where(TranscriptionCheckpoint.job_id == job_id))

    assert asyncio.run(remaining()) is None
    assert not (job_env / f"{job_id}.wav").exists()
    assert post.await_count == (2 if failure == "final_save" else 3)
    assert turns.call_count == 1
