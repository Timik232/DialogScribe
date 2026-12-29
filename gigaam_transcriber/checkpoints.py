"""Per-job state. Only the API loop opens database sessions."""

from __future__ import annotations

import asyncio
from typing import Any

from sqlalchemy import delete, select, update

from .database import async_session_factory
from .models import TranscriptionCheckpoint, TranscriptionJob

_PLAN = -1


async def clear_checkpoint(job_id: str) -> None:
    async with async_session_factory() as db:
        await db.execute(delete(TranscriptionCheckpoint).where(TranscriptionCheckpoint.job_id == job_id))
        await db.commit()


class JobCheckpoint:
    """Bridge the synchronous worker and the provider loop to the job's DB loop."""

    def __init__(self, job_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self.job_id = job_id
        self.loop = loop
        self.public: dict[str, Any] = {}
        self.plan: dict[str, Any] | None = None
        self.texts: dict[int, str] = {}
        self._lock = asyncio.Lock()

    async def _restore(self) -> None:
        async with async_session_factory() as db:
            rows = await db.scalars(
                select(TranscriptionCheckpoint).where(TranscriptionCheckpoint.job_id == self.job_id)
            )
            for row in rows:
                if row.part == _PLAN:
                    self.plan = row.payload
                    self.public = dict(self.plan["public"])
                else:
                    self.texts[row.part] = row.payload["text"]
        if self.texts and self.plan is None:
            raise RuntimeError("Отсутствует план сохранённых частей")
        self.public["parts_done"] = len(self.texts)

    def restore(self) -> None:
        asyncio.run_coroutine_threadsafe(self._restore(), self.loop).result()
        if self.plan is None:
            self.stage("preparing", 0.05)

    def _transition(self, stage: str, progress: float | None):
        fields: dict[str, Any] = {"stage": stage}
        if progress is not None:
            fields.update(progress=progress, result=self.public.copy())
        return (
            update(TranscriptionJob)
            .where(
                TranscriptionJob.id == self.job_id,
                TranscriptionJob.status == "processing",
                TranscriptionJob.stage != "saving",
            )
            .values(**fields)
            .returning(TranscriptionJob.id)
        )

    async def _publish(self, stage: str, progress: float | None) -> None:
        async with async_session_factory() as db:
            if await db.scalar(self._transition(stage, progress)) is None:
                raise asyncio.CancelledError
            await db.commit()

    def stage(self, stage: str, progress: float) -> None:
        asyncio.run_coroutine_threadsafe(self._publish(stage, progress), self.loop).result()

    def _progress(self) -> float:
        return 0.2 + 0.75 * len(self.texts) / max(1, self.public["parts_total"])

    async def _store(self, part: int, payload: dict[str, Any]) -> None:
        async with self._lock, async_session_factory() as db:
            if part == _PLAN:
                self.texts.clear()
            else:
                self.texts[part] = payload["text"]
            self.public["parts_done"] = len(self.texts)
            if await db.scalar(self._transition("transcribing", self._progress())) is None:
                raise asyncio.CancelledError
            if part == _PLAN:
                await db.execute(delete(TranscriptionCheckpoint).where(TranscriptionCheckpoint.job_id == self.job_id))
            db.add(TranscriptionCheckpoint(job_id=self.job_id, part=part, payload=payload))
            await db.commit()

    def begin(self, plan: dict[str, Any], count: int) -> None:
        """A speechless phrase pass may be replaced by a whole-file plan."""
        self.public["parts_total"] = count
        if self.plan is not None and self.plan["kind"] == plan["kind"]:
            if self.plan["public"]["parts_total"] != count or self.plan["layout"] != plan["layout"]:
                raise RuntimeError("Изменилась нарезка записи. Загрузите файл заново.")
            self.stage("transcribing", self._progress())
            return
        self.public["parts_done"] = 0
        self.plan = {**plan, "public": self.public.copy()}
        asyncio.run_coroutine_threadsafe(self._store(_PLAN, self.plan), self.loop).result()

    async def _check_active(self) -> None:
        async with async_session_factory() as db:
            status = await db.scalar(select(TranscriptionJob.status).where(TranscriptionJob.id == self.job_id))
            if status != "processing":
                raise asyncio.CancelledError

    async def before_request(self) -> None:
        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(self._check_active(), self.loop))

    async def record(self, index: int, text: str) -> None:
        future = asyncio.run_coroutine_threadsafe(self._store(index, {"text": text}), self.loop)
        await asyncio.wrap_future(future)

    async def retrying(self) -> None:
        # Another chunk may already have committed a newer count and percentage.
        future = asyncio.run_coroutine_threadsafe(self._publish("retrying", None), self.loop)
        await asyncio.wrap_future(future)
