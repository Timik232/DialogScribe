"""Background transcription jobs — service layer.

Implements docs/design/background-jobs.md phase 1: transcription runs in a
server-side asyncio task whose state lives in the ``transcription_jobs``
table, decoupled from any client connection. Clients submit ``POST /api/jobs``
and poll ``GET /api/jobs/{id}``; a disconnect (screen off, app killed) does
not cancel or lose the work, and the finished result is auto-saved into
``saved_transcriptions`` so it appears in the history.

Concurrency model: one asyncio task per job in the API process (MVP — no
external queue). A module-level semaphore bounds concurrent transcriptions
(GPU/ASR protection); extra jobs wait in ``queued`` state. Job input files
live under ``JOB_STORE_DIR`` (data volume). Interrupted jobs can resume
after a restart; ASR failures retain their input and checkpoint for 24 hours.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid as uuid_lib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.audio_processor import AudioProcessor
from gigaam_transcriber.database import async_session_factory
from gigaam_transcriber.exceptions import ASRError
from gigaam_transcriber.models import TranscriptionJob
from gigaam_transcriber.transcript_processing import original_snapshot, process_saved_input

from .checkpoints import JobCheckpoint, clear_checkpoint

logger = logging.getLogger("dialogscribe-jobs")

JOB_STORE_DIR = Path(
    os.getenv("JOB_STORE_DIR", "/app/data/jobs")
    if os.getenv("JOB_STORE_DIR")
    else str(Path("data") / "jobs")
)

_MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
_CLEANUP_INTERVAL_SECONDS = 300
_RETRY_TTL = timedelta(hours=24)
_ASR_ERROR_STAGE = "asr_error"
_PUBLIC_PROGRESS_KEYS = ("parts_done", "parts_total", "effective_mode", "speaker_count", "warning")
_job_semaphore: asyncio.Semaphore | None = None
_task_registry: dict[str, asyncio.Task[None]] = {}
_running_jobs: set[str] = set()
_stopping = False


class JobNotRetryableError(Exception):
    """The owner requested retry, but there is no resumable attempt."""


def _semaphore() -> asyncio.Semaphore:
    global _job_semaphore
    if _job_semaphore is None:
        _job_semaphore = asyncio.Semaphore(_MAX_CONCURRENT_JOBS)
    return _job_semaphore


def _validate_upload_filename(filename: str | None) -> str:
    """Basename-only, bounded-length filename for storage."""
    name = (filename or "").strip()
    if not name or len(name) > 255:
        raise ValueError("Invalid filename")
    if "/" in name or "\\" in name or name in (".", ".."):
        raise ValueError("Invalid filename")
    return name


def ensure_job_store() -> Path:
    JOB_STORE_DIR.mkdir(parents=True, exist_ok=True)
    return JOB_STORE_DIR


def new_job_id() -> str:
    return str(uuid_lib.uuid4())


def job_input_path(job_id: str, filename: str) -> Path:
    return ensure_job_store().resolve() / f"{job_id}{Path(filename).suffix.lower()}"


def _stored_input(path: str) -> Path | None:
    """Reject legacy spooled uploads and paths that could escape the job store."""
    if not path:
        return None
    candidate = Path(path)
    if (
        candidate.name != ".."
        and candidate.parent.resolve() == JOB_STORE_DIR.resolve()
        and not candidate.is_symlink()
    ):
        return candidate
    return None


def _input_exists(job: TranscriptionJob) -> bool:
    path = _stored_input(job.input_path)
    return path is not None and path.is_file()


async def create_job(
    user_id: str,
    *,
    input_path: str,
    input_filename: str | None,
    input_size_bytes: int | None,
    params: dict[str, Any],
    job_id: str | None = None,
) -> TranscriptionJob:
    """Insert a queued job row and return it (committed)."""
    job = TranscriptionJob(
        id=job_id or new_job_id(),
        user_id=user_id,
        status="queued",
        stage="queued",
        progress=0.0,
        params=params,
        input_filename=input_filename,
        input_path=str(input_path),
        input_size_bytes=input_size_bytes,
    )
    async with async_session_factory() as db:
        db.add(job)
        await db.commit()
    return job


async def update_job(
    job_id: str,
    *,
    session: AsyncSession | None = None,
    **fields: Any,
) -> bool:
    """Atomically claim queued work or publish an update from its active worker."""
    claim = fields.get("status") == "processing"
    stmt = update(TranscriptionJob).where(
        TranscriptionJob.id == job_id,
        TranscriptionJob.status == ("queued" if claim else "processing"),
    )
    if "status" not in fields:
        stmt = stmt.where(TranscriptionJob.stage != "saving")
    stmt = stmt.values(**fields).returning(TranscriptionJob.id)
    if session is not None:
        return (await session.scalar(stmt)) is not None
    async with async_session_factory() as db:
        applied = (await db.scalar(stmt)) is not None
        await db.commit()
        return applied


async def get_job(job_id: str, user_id: str) -> TranscriptionJob | None:
    async with async_session_factory() as db:
        obj = (
            await db.execute(
                select(TranscriptionJob).where(
                    TranscriptionJob.id == job_id,
                    TranscriptionJob.user_id == user_id,
                )
            )
        ).scalar_one_or_none()
        # Detach a fully-loaded copy for safe attribute access after close.
        if obj is not None:
            await db.refresh(obj)
        return obj


async def list_jobs(user_id: str, *, active_only: bool = False) -> list[TranscriptionJob]:
    async with async_session_factory() as db:
        stmt = select(TranscriptionJob).where(TranscriptionJob.user_id == user_id)
        if active_only:
            stmt = stmt.where(TranscriptionJob.status.notin_(TranscriptionJob.TERMINAL_STATUSES))
        stmt = stmt.order_by(TranscriptionJob.created_at.desc()).limit(100)
        rows = (await db.execute(stmt)).scalars().all()
        for row in rows:
            await db.refresh(row)
        return list(rows)


def job_status_payload(job: TranscriptionJob) -> dict[str, Any]:
    """Public JSON shape returned by the jobs API."""
    result = job.result or {}
    # Commit the durable result first, but don't end polling until the worker
    # has finished its cleanup. Cancel and resumable failures remain immediate.
    worker = _task_registry.get(job.id)
    finalizing = (
        worker is not None and not worker.done()
        and job.status in ("completed", "failed") and not _has_retry_window(job)
    )
    return {
        "id": job.id,
        "status": "processing" if finalizing else job.status,
        "stage": "saving" if finalizing else job.stage,
        "progress": min(job.progress, 0.97) if finalizing else job.progress,
        "filename": job.input_filename,
        "created_at": job.created_at.isoformat() + "Z" if job.created_at else None,
        "updated_at": job.updated_at.isoformat() + "Z" if job.updated_at else None,
        "started_at": job.started_at.isoformat() + "Z" if job.started_at else None,
        "finished_at": job.finished_at.isoformat() + "Z" if job.finished_at and not finalizing else None,
        "error": None if finalizing else job.error,
        "saved_transcription_id": None if finalizing else job.saved_transcription_id,
        "result": job.result if job.status == "completed" and not finalizing else None,
        "retryable": _has_retry_window(job) and _input_exists(job),
        **{key: result.get(key) for key in _PUBLIC_PROGRESS_KEYS},
    }


def _has_retry_window(job: TranscriptionJob) -> bool:
    return (
        job.status == "failed"
        and job.stage == _ASR_ERROR_STAGE
        and bool(job.input_path)
        and job.finished_at is not None
        and job.finished_at > datetime.utcnow() - _RETRY_TTL
    )


async def retry_job(job_id: str, user_id: str, transcriber: Any) -> TranscriptionJob | None:
    """Requeue exactly the failed attempt the owner saw, keeping its checkpoint."""
    job = await get_job(job_id, user_id)
    if job is None:
        return None
    if not _has_retry_window(job) or not _input_exists(job):
        raise JobNotRetryableError
    if previous := _task_registry.get(job_id):
        await asyncio.shield(previous)
    async with async_session_factory() as db:
        stmt = (
            update(TranscriptionJob)
            .where(
                TranscriptionJob.id == job_id,
                TranscriptionJob.user_id == user_id,
                TranscriptionJob.status == "failed",
                TranscriptionJob.stage == _ASR_ERROR_STAGE,
                TranscriptionJob.finished_at == job.finished_at,
                TranscriptionJob.finished_at > datetime.utcnow() - _RETRY_TTL,
                TranscriptionJob.input_path == job.input_path,
            )
            .values(status="queued", stage="queued", error=None, started_at=None, finished_at=None)
            .returning(TranscriptionJob)
        )
        queued = await db.scalar(stmt)
        if queued is None:
            raise JobNotRetryableError
        await db.commit()
    await launch_job(queued, transcriber)
    return queued


async def cancel_job(job_id: str, user_id: str) -> dict[str, Any]:
    """Cancel live work or discard a retained ASR failure."""
    async with async_session_factory() as db:
        stmt = (
            update(TranscriptionJob)
            .where(
                TranscriptionJob.id == job_id,
                TranscriptionJob.user_id == user_id,
                or_(
                    TranscriptionJob.status.in_(("queued", "processing")),
                    (TranscriptionJob.status == "failed")
                    & (TranscriptionJob.stage == _ASR_ERROR_STAGE),
                ),
            )
            .values(
                status="cancelled", stage="cancelled", error=None, finished_at=datetime.utcnow()
            )
            .returning(TranscriptionJob)
        )
        job = await db.scalar(stmt)
        if job is not None:
            await db.commit()
    if job is None:
        job = await get_job(job_id, user_id)
        return job_status_payload(job) if job is not None else {"error": "not_found"}
    # A running thread may still be reading the input or waiting for a
    # checkpoint write. That worker will clean up after it exits.
    await _cleanup_terminal_job(job)
    return job_status_payload(job)


async def _cleanup_terminal_job(job: TranscriptionJob) -> None:
    if job.id in _running_jobs or not job.input_path or _has_retry_window(job):
        return
    async with async_session_factory() as db:
        if job.stage == _ASR_ERROR_STAGE:
            # Race an already-started retry in the database, before unlinking.
            expired = await db.scalar(
                update(TranscriptionJob)
                .where(
                    TranscriptionJob.id == job.id,
                    TranscriptionJob.status == "failed",
                    TranscriptionJob.stage == _ASR_ERROR_STAGE,
                    or_(
                        TranscriptionJob.finished_at.is_(None),
                        TranscriptionJob.finished_at <= datetime.utcnow() - _RETRY_TTL,
                    ),
                )
                .values(stage="error")
                .returning(TranscriptionJob.id)
            )
            if expired is None:
                return
            await db.commit()
        try:
            if path := _stored_input(job.input_path):
                path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove input for job %s", job.id)
            return
        await clear_checkpoint(job.id)
        # An empty path releases the cleanup obligation without deleting history.
        await db.execute(
            update(TranscriptionJob).where(TranscriptionJob.id == job.id).values(input_path="")
        )
        await db.commit()


async def _remove_abandoned_uploads() -> None:
    """Only collect old job-shaped files left between move and INSERT."""
    if not JOB_STORE_DIR.is_dir():
        return
    cutoff = time.time() - 3600
    formats = AudioProcessor.AUDIO_FORMATS | AudioProcessor.VIDEO_FORMATS
    for path in JOB_STORE_DIR.iterdir():
        if path.suffix not in formats or path.is_symlink() or not path.is_file():
            continue
        try:
            candidate = uuid_lib.UUID(path.stem)
        except ValueError:
            continue
        if candidate.version != 4 or str(candidate) != path.stem:
            continue
        try:
            if path.stat().st_mtime >= cutoff:
                continue
            async with async_session_factory() as db:
                if await db.scalar(select(TranscriptionJob.id).where(TranscriptionJob.id == path.stem)):
                    continue
            path.unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not clean abandoned upload %s", candidate)


async def clean_up_jobs() -> None:
    """Retry unfinished artifact cleanup and expire old ASR failures."""
    async with async_session_factory() as db:
        jobs = (await db.scalars(
            select(TranscriptionJob).where(
                TranscriptionJob.status.in_(TranscriptionJob.TERMINAL_STATUSES),
                TranscriptionJob.input_path != "",
                or_(
                    TranscriptionJob.stage != _ASR_ERROR_STAGE,
                    TranscriptionJob.finished_at.is_(None),
                    TranscriptionJob.finished_at <= datetime.utcnow() - _RETRY_TTL,
                ),
            )
        )).all()
    for job in jobs:
        try:
            await _cleanup_terminal_job(job)
        except Exception:
            logger.exception("Artifact cleanup failed for job %s", job.id)
    await _remove_abandoned_uploads()


async def run_job_cleanup() -> None:
    while True:
        try:
            await clean_up_jobs()
        except Exception:
            logger.exception("Job cleanup sweep failed")
        await asyncio.sleep(_CLEANUP_INTERVAL_SECONDS)


async def _run_job(
    job_id: str,
    user_id: str,
    transcriber: Any,
) -> None:
    """Hold the worker slot until inference and its checkpoint writes have exited."""
    async with _semaphore():
        if _stopping:
            return
        _running_jobs.add(job_id)
        try:
            job = await get_job(job_id, user_id)
            if job is None or not await update_job(
                job_id,
                status="processing",
                stage="preparing",
                started_at=datetime.utcnow(),
                progress=max(job.progress, 0.05),
            ):
                return
            if not _input_exists(job):
                await update_job(
                    job_id, status="failed", stage="error",
                    error="Job input is no longer available", finished_at=datetime.utcnow(),
                )
                return
            checkpoint = JobCheckpoint(job_id, asyncio.get_running_loop())
            await _process_job(job, transcriber, checkpoint)
        except asyncio.CancelledError:
            # The checkpoint bridge raises this when cancellation wins in DB.
            job = await get_job(job_id, user_id)
            if job is not None and job.status != "cancelled":
                raise
        except SQLAlchemyError as exc:
            # SQL errors may contain the transcript in the bound parameters.
            logger.error("Storage failure for job %s: %s", job_id, type(exc).__name__)
            transient = isinstance(exc, OperationalError) or getattr(exc, "connection_invalidated", False)
            await update_job(
                job_id, status="failed", stage=_ASR_ERROR_STAGE if transient else "error",
                error="Не удалось сохранить данные обработки.", finished_at=datetime.utcnow(),
            )
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            await update_job(
                job_id,
                status="failed",
                stage=_ASR_ERROR_STAGE if isinstance(exc, ASRError) else "error",
                error=f"{type(exc).__name__}: {exc}",
                finished_at=datetime.utcnow(),
            )
        finally:
            _running_jobs.discard(job_id)
            job = await get_job(job_id, user_id)
            if job is not None and job.status in TranscriptionJob.TERMINAL_STATUSES:
                await _cleanup_terminal_job(job)


async def _process_job(job: TranscriptionJob, transcriber: Any, checkpoint: JobCheckpoint) -> None:
    from gigaam_transcriber.usage import track_usage
    from routers._persistence import persist_transcription_result

    started = time.monotonic()
    job_id, user_id = job.id, job.user_id
    params = job.params or {}
    diarization = params.get("diarization", "none")
    result = await asyncio.to_thread(
        transcriber.transcribe,
        input_path=job.input_path,
        diarization=diarization,
        language=params.get("language") or "ru",
        denoise=params.get("denoise", "none"),
        provider_preference=params.get("provider_preference"),
        checkpoint=checkpoint,
    )

    if not await update_job(job_id, stage="saving", progress=0.97):
        return

    segments = [
        {
            "text": s.text,
            "start": s.start,
            "end": s.end,
            **({"speaker": s.speaker} if s.speaker is not None else {}),
            **({"confidence": s.confidence} if s.confidence is not None else {}),
        }
        for s in result.segments
    ]
    # Checkpoints contain raw ASR pieces. A retry only processes the newly
    # assembled transcript, never a previously published job result.
    async with async_session_factory() as db:
        text, processed_segments = await process_saved_input(
            db, user_id, result.text, segments,
            params.get("clean_fillers"), params.get("use_dictionary"),
        )
    original = (
        original_snapshot(result.text, segments)
        if (text, processed_segments) != (result.text, segments)
        else None
    )
    result_payload = {
        **checkpoint.public,
        "segments": processed_segments,
        "duration": result.duration,
        "text": text,
        "language": result.language,
        "synthetic_whole_file": result.metadata.get("synthetic_whole_file", diarization == "none"),
        "revision": 1 if original is not None else 0,
    }
    persistence_payload = {**result_payload, "_original": original} if original else result_payload

    completion = {
        "status": "completed", "stage": "done", "progress": 1.0, "result": result_payload,
        "finished_at": datetime.utcnow(),
    }
    saved_id: str | None = None
    try:
        async with async_session_factory() as db:
            saved = await persist_transcription_result(
                db,
                user_id,
                persistence_payload,
                origin="job",
                filename=job.input_filename,
            )
            saved_id = saved.id if saved is not None else None
            # Publish history and completion together. If DELETE won while
            # generating the title, closing the session rolls back the insert.
            if not await update_job(job_id, session=db, **completion, saved_transcription_id=saved_id):
                return
            await db.commit()
        if saved_id is None:
            logger.warning("Job %s produced no persistable text", job_id)
    except Exception:
        logger.exception("Job %s: auto-save failed", job_id)
        saved_id = None
        if not await update_job(job_id, **completion):
            return

    duration_minutes = (result.duration or 0.0) / 60
    try:
        async with async_session_factory() as db:
            await track_usage(db, user_id, "transcription_minutes", duration_minutes)
            await track_usage(db, user_id, "file_upload", 1.0)
            await db.commit()
    except Exception:
        logger.exception("Job %s: usage tracking failed", job_id)

    logger.info(
        "Job %s completed in %.1fs (saved_transcription=%s)",
        job_id,
        time.monotonic() - started,
        saved_id,
    )


async def launch_job(job: TranscriptionJob, transcriber: Any) -> asyncio.Task[None]:
    """Schedule at most one task for a job ID in this process."""
    job_id = job.id
    existing = _task_registry.get(job_id)
    if existing is not None and not existing.done():
        return existing

    def forget(task: asyncio.Task[None]) -> None:
        if _task_registry.get(job_id) is task:
            del _task_registry[job_id]
        if not task.cancelled() and (exc := task.exception()) is not None:
            logger.error("Job %s worker exited unexpectedly", job_id, exc_info=exc)

    task = asyncio.create_task(
        _run_job(job_id, job.user_id, transcriber), name=f"job-{job_id}"
    )
    _task_registry[job_id] = task
    task.add_done_callback(forget)
    return task


async def recover_stale_jobs(transcriber: Any) -> None:
    """Requeue interrupted work without touching live in-process attempts."""
    async with async_session_factory() as db:
        await db.execute(
            update(TranscriptionJob)
            .where(TranscriptionJob.status == "processing", TranscriptionJob.id.notin_(_task_registry))
            .values(status="queued", stage="queued", started_at=None)
        )
        rows = (await db.scalars(
            select(TranscriptionJob).where(TranscriptionJob.status == "queued")
            .order_by(TranscriptionJob.created_at, TranscriptionJob.id)
        )).all()
        await db.commit()
    for row in rows:
        await launch_job(row, transcriber)
    logger.info("Startup scheduled %d queued transcription job(s)", len(rows))


async def shutdown_jobs() -> None:
    """Drain running workers without starting queued jobs during shutdown."""
    global _stopping, _job_semaphore
    _stopping = True
    try:
        await asyncio.gather(*_task_registry.values(), return_exceptions=True)
    finally:
        _job_semaphore = None
        _stopping = False
