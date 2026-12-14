"""In-memory background jobs for summary generation.

Why (docs/design/summary-long-request-timeout.md): the summary of a long
transcript is a chain of dozens of sequential LLM calls — 18–23 min for a 6 h
recording. Inside one HTTP request the reverse proxy cuts it after 600 s and
the finished result is thrown away. Here the request only registers a job and
returns at once; the chain runs in a detached asyncio task and the client
polls for status and result.

Deliberately NOT persisted (owner's decision 2026-11-29): the store is process
memory. A job survives the client going away, the proxy timeout and page
reloads, but not a container restart; the result is never written to
saved_transcriptions — the client picks it up by polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
import uuid
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from gigaam_transcriber.summarizer import SummaryContextError, SummaryIncompleteError

logger = logging.getLogger("dialogscribe-summary-jobs")

QUEUED = "queued"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"
TERMINAL = frozenset({COMPLETED, FAILED, CANCELLED})


class SummaryJobCancelledError(Exception):
    """Raised inside the compute thread when the user cancelled the job."""


class SummaryJobLimitError(Exception):
    """Raised by create_summary_job: the user already runs too many jobs."""


@dataclass
class SummaryJob:
    id: str
    user_id: str
    status: str = QUEUED
    stage: str = QUEUED
    progress: float = 0.0
    chunks_done: int = 0
    chunks_total: int = 0
    result: dict[str, Any] | None = None
    error: dict[str, str] | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    cancel_requested: bool = False
    # Kept only until a terminal state is reached; repr=False so a stray log
    # line never dumps a transcript.
    text: str = field(default="", repr=False)
    system_prompt: str = field(default="", repr=False)
    model: str | None = None

    def is_terminal(self) -> bool:
        return self.status in TERMINAL

    def drop_input(self) -> None:
        self.text = ""
        self.system_prompt = ""


_jobs: dict[str, SummaryJob] = {}
_tasks: set[asyncio.Task] = set()
# One semaphore per event loop (see _semaphore).
_semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _ttl_seconds() -> int:
    """How long a finished job stays fetchable (default 2 h)."""
    return _int_env("SUMMARY_JOB_TTL_S", 7200)


def _max_finished_per_user() -> int:
    return _int_env("SUMMARY_JOB_MAX_FINISHED_PER_USER", 20)


def _max_finished_total() -> int:
    return _int_env("SUMMARY_JOB_MAX_FINISHED", 500)


def _max_active_per_user() -> int:
    """Queued + running jobs one user may hold (each keeps its text in memory
    while it waits for a slot)."""
    return _int_env("MAX_ACTIVE_SUMMARY_JOBS_PER_USER", 2)


def _semaphore() -> asyncio.Semaphore:
    # One semaphore per event loop: a loop-bound primitive must not leak
    # between loops (tests spin up several).
    loop = asyncio.get_running_loop()
    sem = _semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(_int_env("MAX_CONCURRENT_SUMMARY_JOBS", 2))
        _semaphores[loop] = sem
    return sem


def clear_store() -> None:
    """Test helper: forget every job (running tasks keep going, their updates
    land on detached objects)."""
    _jobs.clear()


def _sweep(now: datetime | None = None) -> None:
    """Drop expired/over-cap finished jobs. Cheap; called on create and get."""
    now = now or datetime.now(timezone.utc)
    ttl = _ttl_seconds()
    finished: list[SummaryJob] = []
    for job in list(_jobs.values()):
        if not job.is_terminal():
            continue
        finished_at = job.finished_at or job.created_at
        if (now - finished_at).total_seconds() > ttl:
            _jobs.pop(job.id, None)
        else:
            finished.append(job)
    finished.sort(key=lambda j: j.finished_at or j.created_at)  # oldest first

    per_user: dict[str, list[SummaryJob]] = {}
    for job in finished:
        per_user.setdefault(job.user_id, []).append(job)
    cap = _max_finished_per_user()
    for jobs in per_user.values():
        for job in jobs[: max(0, len(jobs) - cap)]:
            _jobs.pop(job.id, None)
    for job in finished[: max(0, len(finished) - _max_finished_total())]:
        _jobs.pop(job.id, None)


def get_job(job_id: str, user_id: str) -> SummaryJob | None:
    _sweep()
    job = _jobs.get(job_id)
    if job is None or job.user_id != user_id:
        return None
    return job


def job_payload(job: SummaryJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "status": job.status,
        "cancel_requested": job.cancel_requested,
        "stage": job.stage,
        "progress": round(job.progress, 3),
        "chunks_done": job.chunks_done,
        "chunks_total": job.chunks_total,
        "result": job.result,
        "error": job.error,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
    }


def request_cancel(job: SummaryJob) -> dict[str, Any]:
    """Ask a running job to stop at the next LLM-call boundary; a job that has
    not started yet is cancelled immediately."""
    if not job.is_terminal():
        job.cancel_requested = True
        if job.status == QUEUED:
            job.status = CANCELLED
            job.stage = CANCELLED
            job.finished_at = datetime.now(timezone.utc)
            job.drop_input()
    return job_payload(job)


def create_summary_job(
    user_id: str,
    text: str,
    system_prompt: str,
    *,
    model: str | None,
    llm_client: Any,
    compute: Callable[..., str],
) -> SummaryJob:
    """Register a job and launch it detached from the request. Returns at once.

    Raises ``SummaryJobLimitError`` when the user already holds
    ``MAX_ACTIVE_SUMMARY_JOBS_PER_USER`` queued/running jobs.
    """
    _sweep()
    active = sum(1 for j in _jobs.values() if j.user_id == user_id and not j.is_terminal())
    if active >= _max_active_per_user():
        raise SummaryJobLimitError(
            f"Too many active summary jobs ({active}); wait for or cancel one of them"
        )
    job = SummaryJob(
        id=str(uuid.uuid4()),
        user_id=user_id,
        text=text,
        system_prompt=system_prompt,
        model=model,
    )
    _jobs[job.id] = job
    task = asyncio.create_task(_run(job, llm_client, compute), name=f"summary-job-{job.id}")
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    logger.info("Summary job %s created (%d chars)", job.id, len(text))
    return job


async def _set_progress(
    job: SummaryJob, stage: str, done: int, total: int
) -> None:
    if job.is_terminal():
        return
    job.stage = stage
    if stage == "map":
        job.chunks_done, job.chunks_total = done, total
        job.progress = 0.95 * (done / total) if total > 0 else 0.0
    else:
        job.progress = 0.95 + 0.04 * (done / total) if total > 0 else 0.95


async def _run(
    job: SummaryJob,
    llm_client: Any,
    compute: Callable[..., str],
) -> None:
    """Carry one job to a terminal state; never leaves it queued/running.

    The only exception that escapes is ``asyncio.CancelledError`` (event loop
    shutdown): a task cancelled while still waiting for its slot must not stay
    ``queued`` forever, so it is marked cancelled first.
    """
    started = time.monotonic()
    try:
        async with _semaphore():
            if job.cancel_requested or job.status == CANCELLED:
                return
            job.status = RUNNING
            job.started_at = datetime.now(timezone.utc)
            loop = asyncio.get_running_loop()

            def progress(stage: str, done: int, total: int) -> None:
                # Runs in the worker thread before each LLM call.
                if job.cancel_requested:
                    raise SummaryJobCancelledError()
                asyncio.run_coroutine_threadsafe(_set_progress(job, stage, done, total), loop)

            try:
                markdown = await asyncio.to_thread(
                    compute, job.text, job.system_prompt, llm_client, job.model, progress
                )
            except SummaryJobCancelledError:
                job.status, job.stage = CANCELLED, CANCELLED
            except SummaryIncompleteError as exc:
                logger.warning("Summary job %s: incomplete model output: %s", job.id, exc)
                job.status, job.stage = FAILED, "error"
                job.error = {"code": "upstream_incomplete", "message": str(exc)}
            except SummaryContextError as exc:
                logger.warning("Summary job %s: model context limit exceeded", job.id)
                job.status, job.stage = FAILED, "error"
                job.error = {"code": "upstream_context_exceeded", "message": str(exc)}
            except ValueError as exc:
                logger.warning("Summary job %s rejected: %s", job.id, exc)
                job.status, job.stage = FAILED, "error"
                job.error = {"code": "invalid_request", "message": str(exc)}
            except ConnectionError:
                logger.warning("Summary job %s: LLM provider unavailable", job.id)
                job.status, job.stage = FAILED, "error"
                job.error = {
                    "code": "upstream_unavailable",
                    "message": "Upstream LLM provider is unavailable",
                }
            except Exception:
                logger.exception("Summary job %s failed", job.id)
                job.status, job.stage = FAILED, "error"
                job.error = {"code": "internal_error", "message": "Internal server error"}
            else:
                job.status, job.stage, job.progress = COMPLETED, "done", 1.0
                job.result = {"summary_markdown": markdown}
            finally:
                job.drop_input()

            job.finished_at = datetime.now(timezone.utc)
            logger.info(
                "Summary job %s %s in %.1fs",
                job.id,
                job.status,
                time.monotonic() - started,
            )
    except asyncio.CancelledError:
        if not job.is_terminal():
            job.status, job.stage = CANCELLED, CANCELLED
        job.finished_at = job.finished_at or datetime.now(timezone.utc)
        job.drop_input()
        raise

    if job.status == COMPLETED:
        await _track_usage(job.id, job.user_id)


async def _track_usage(job_id: str, user_id: str) -> None:
    # Fresh session: the request-scoped one is long gone by now.
    try:
        from gigaam_transcriber.database import async_session_factory
        from gigaam_transcriber.usage import track_usage

        async with async_session_factory() as db:
            await track_usage(db, user_id, "llm_call", 1.0)
            await db.commit()
    except Exception:
        logger.exception("Summary job %s: usage tracking failed", job_id)


async def wait_for_tasks(timeout: float = 5.0) -> None:
    """Test helper: wait until every launched job task has finished."""
    pending = [t for t in _tasks if not t.done()]
    if pending:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout)
