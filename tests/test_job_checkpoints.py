"""Use the real WAV slicer, worker bridge and transactional store, not a live model."""

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gigaam_transcriber import jobs
from gigaam_transcriber.data_models import SpeakerSegment
from gigaam_transcriber.database import Base
from gigaam_transcriber.exceptions import ASRError, DiarizationError
from gigaam_transcriber.litellm_client import LiteLLMASRClient
from gigaam_transcriber.transcriber import GigaAMTranscriber

AUDIO = Path(__file__).parent / "fixtures" / "vad_speech_4s.wav"


@pytest.mark.asyncio
async def test_cancel_during_gateway_backoff_prevents_next_post(running_job, monkeypatch):
    from gigaam_transcriber.checkpoints import JobCheckpoint

    transcriber = GigaAMTranscriber(hf_token="test", asr_url="https://asr.example.org")
    monkeypatch.setattr(transcriber, "_get_speaker_segments", Mock(return_value=[SpeakerSegment(0, 4, "A")]))
    loop = asyncio.get_running_loop()
    request = httpx.Request("POST", "http://x")
    attempts = []

    async def cancel_on_failure(self, *args, **kwargs):
        assert args[0] == "https://asr.example.org/v1/audio/transcriptions"
        attempts.append(1)
        if len(attempts) == 1:
            await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                jobs.update_job(running_job, status="cancelled"), loop,
            ))
            return httpx.Response(502, request=request)
        return httpx.Response(200, request=request, json={"text": "поздно"})

    monkeypatch.setattr(httpx.AsyncClient, "post", cancel_on_failure)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.to_thread(
            transcriber.transcribe, AUDIO, diarization="pyannote", checkpoint=JobCheckpoint(running_job, loop),
        )
    assert len(attempts) == 1


@pytest_asyncio.fixture
async def running_job(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/jobs.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(jobs, "async_session_factory", factory)
    monkeypatch.setattr("gigaam_transcriber.checkpoints.async_session_factory", factory)
    job = await jobs.create_job(
        "owner", input_path=str(AUDIO), input_filename=AUDIO.name,
        input_size_bytes=AUDIO.stat().st_size, params={},
    )
    await jobs.update_job(job.id, status="processing")
    try:
        yield job.id
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_orphan_sweep_respects_age_ownership_and_symlinks(running_job, tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setattr(jobs, "JOB_STORE_DIR", root)
    orphan = jobs.job_input_path(jobs.new_job_id(), "audio.wav")
    fresh = jobs.job_input_path(jobs.new_job_id(), "audio.wav")
    owned = jobs.job_input_path(running_job, "audio.wav")
    other = root / "notes.wav"
    link = jobs.job_input_path(jobs.new_job_id(), "audio.wav")
    for path in (orphan, fresh, owned, other):
        path.write_bytes(b"fixture")
        if path != fresh:
            os.utime(path, (1, 1))
    link.symlink_to(other)
    await jobs.update_job(running_job, input_path=str(owned))
    await jobs.clean_up_jobs()
    assert not orphan.exists()
    assert fresh.exists() and owned.exists() and other.exists() and link.is_symlink()


@pytest.mark.asyncio
async def test_retry_stage_cannot_overwrite_committed_progress(running_job):
    from gigaam_transcriber.checkpoints import JobCheckpoint

    cp = JobCheckpoint(running_job, asyncio.get_running_loop())
    await asyncio.to_thread(cp.begin, {"kind": "test", "layout": []}, 2)
    await jobs.update_job(running_job, progress=0.575, result={"parts_done": 1, "parts_total": 2})
    await cp.retrying()
    status = await jobs.get_job(running_job, "owner")
    assert status.stage == "retrying"
    assert status.progress == pytest.approx(0.575)
    assert status.result["parts_done"] == 1


@pytest.mark.asyncio
async def test_resume_after_second_turn_failure(running_job, monkeypatch):
    from gigaam_transcriber.checkpoints import JobCheckpoint, clear_checkpoint

    transcriber = GigaAMTranscriber(hf_token="test")
    turns = Mock(return_value=[SpeakerSegment(0, 2, "A"), SpeakerSegment(2, 4, "B")])
    monkeypatch.setattr(transcriber, "_get_speaker_segments", turns)
    post = AsyncMock(side_effect=["первая", ASRError("offline"), "вторая"])
    monkeypatch.setattr(LiteLLMASRClient, "_post_transcription", post)

    async def run():
        return await asyncio.to_thread(
            transcriber.transcribe, AUDIO, diarization="pyannote",
            checkpoint=JobCheckpoint(running_job, asyncio.get_running_loop()),
        )

    with pytest.raises(ASRError, match="offline"):
        await run()
    job = await jobs.get_job(running_job, "owner")
    assert job.stage == "transcribing"
    assert job.result["parts_done"] == 1
    assert job.result["parts_total"] == job.result["speaker_count"] == 2
    assert 0.1 < job.progress < 0.95
    assert "первая" not in str(job.result)
    result = await run()
    assert [(s.speaker, s.text) for s in result.segments] == [("A", "первая"), ("B", "вторая")]
    assert turns.call_count == 1
    assert post.await_count == 3
    await clear_checkpoint(running_job)
    post.side_effect = ["новая", "запись"]
    assert (await run()).text == "новая запись"
    assert turns.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True])
async def test_fallback_is_visible(running_job, monkeypatch, empty):
    from gigaam_transcriber.checkpoints import JobCheckpoint

    transcriber = GigaAMTranscriber(hf_token="test")
    turns = Mock(side_effect=[[] if empty else DiarizationError("offline"), [SpeakerSegment(0, 4, "А")]])
    monkeypatch.setattr(transcriber, "_get_speaker_segments", turns)
    monkeypatch.setattr(LiteLLMASRClient, "_post_transcription", AsyncMock(return_value="речь"))
    checkpoint = JobCheckpoint(running_job, asyncio.get_running_loop())
    result = await asyncio.to_thread(transcriber.transcribe, AUDIO, diarization="pyannote", checkpoint=checkpoint)
    assert [c.kwargs["mode"] for c in turns.call_args_list] == ["pyannote", "hybrid"]
    assert result.segments[0].speaker == "А"
    assert checkpoint.public["effective_mode"] == "hybrid"
    assert checkpoint.public["warning"]
    assert checkpoint.public["parts_done"] == checkpoint.public["parts_total"] == 1


@pytest.mark.asyncio
async def test_missing_token_and_unavailable_hybrid_keep_whole_text(running_job, monkeypatch):
    from gigaam_transcriber.checkpoints import JobCheckpoint

    monkeypatch.delenv("HF_TOKEN", raising=False)
    transcriber = GigaAMTranscriber()
    turns = Mock(side_effect=DiarizationError("offline"))
    monkeypatch.setattr(transcriber, "_get_speaker_segments", turns)
    monkeypatch.setattr(LiteLLMASRClient, "_post_transcription", AsyncMock(return_value="текст"))
    checkpoint = JobCheckpoint(running_job, asyncio.get_running_loop())
    result = await asyncio.to_thread(transcriber.transcribe, AUDIO, diarization="pyannote", checkpoint=checkpoint)
    assert [c.kwargs["mode"] for c in turns.call_args_list] == ["hybrid"]
    assert result.text == "текст"
    assert result.metadata["synthetic_whole_file"]
    assert checkpoint.public["effective_mode"] == "none"
    assert "без спикеров" in checkpoint.public["warning"]


@pytest.mark.asyncio
async def test_parallel_chunks_resume_by_position_not_completion_order(running_job, monkeypatch):
    from gigaam_transcriber.checkpoints import JobCheckpoint

    transcriber = GigaAMTranscriber(chunk_duration=2, chunk_threshold=3)
    monkeypatch.setattr("gigaam_transcriber.transcriber.ASR_CHUNK_CONCURRENCY", 2)
    calls = []
    saved = asyncio.Event()
    original = JobCheckpoint.record

    async def record(self, index, text):
        await original(self, index, text)
        if index == 1:
            saved.set()

    async def transcribe(self, audio_path, **kwargs):
        name = Path(audio_path).stem
        calls.append(name)
        if name == "chunk-00000" and calls.count(name) == 1:
            await asyncio.wait_for(saved.wait(), 5)
            raise ASRError("offline")
        return name

    monkeypatch.setattr(JobCheckpoint, "record", record)
    monkeypatch.setattr(LiteLLMASRClient, "transcribe", transcribe)
    loop = asyncio.get_running_loop()
    with pytest.raises(ASRError, match="offline"):
        await asyncio.to_thread(transcriber.transcribe, AUDIO, checkpoint=JobCheckpoint(running_job, loop))
    result = await asyncio.to_thread(transcriber.transcribe, AUDIO, checkpoint=JobCheckpoint(running_job, loop))
    assert result.text == "chunk-00000 chunk-00001"
    assert calls.count("chunk-00000") == 2
    assert calls.count("chunk-00001") == 1
