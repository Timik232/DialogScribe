"""Background transcription jobs — REST API.

``POST /api/jobs``        upload + create, returns immediately with a job id
``GET /api/jobs``        the user's jobs (active first, recent history)
``GET /api/jobs/{id}``   status/progress/result for polling
``POST /api/jobs/{id}/retry`` resume a retained ASR failure
``DELETE /api/jobs/{id}`` cancel

The mobile-UX contract (docs/design/background-jobs.md): the client may
disappear at any point — screen off, app killed, network drop — and the
work still finishes on the server, lands in saved-transcriptions, and is
discoverable by polling or from the history page.
"""

from __future__ import annotations

import os
import shutil
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.auth import get_current_user
from gigaam_transcriber.database import get_db
from gigaam_transcriber.jobs import (
    JobNotRetryableError,
    _validate_upload_filename,
    cancel_job,
    create_job,
    get_job,
    job_input_path,
    job_status_payload,
    launch_job,
    list_jobs,
    new_job_id,
    retry_job,
)
from gigaam_transcriber.limits import check_limit
from gigaam_transcriber.models import User
from gigaam_transcriber.rate_limit import user_rate_limit
from routers._helpers import _map_diarization, logger
from routers._uploads import spool_upload

router = APIRouter(prefix="/api/jobs", tags=["jobs"])

# Фронтенд присылает {none, simple, advanced}; API-потребители могут слать
# и «внутренние» имена режимов {pyannote, hybrid} — принимаем оба словаря
# и нормализуем к DiarizationMode через _map_diarization (как /api/transcribe
# и autoflow). Раньше «advanced» проходил валидацию, но без маппинга уезжал
# в transcribe(), где неизвестный режим молча давал [] → EmptyAudioError.
_ALLOWED_DIARIZATION = {"none", "simple", "advanced", "pyannote", "hybrid", "segments"}
_ALLOWED_DENOISE = {"none", "light", "medium"}
_MAX_LANG_LEN = 8


def _clean_params(
    diarization_mode: str | None,
    language: str | None,
    denoise: str | None,
    provider_preference: str | None,
) -> dict[str, Any]:
    dio = (diarization_mode or "none").strip().lower()
    if dio not in _ALLOWED_DIARIZATION:
        raise HTTPException(status_code=400, detail="Invalid diarization_mode")
    dio = _map_diarization(dio)
    den = (denoise or "none").strip().lower()
    if den not in _ALLOWED_DENOISE:
        raise HTTPException(status_code=400, detail="Invalid denoise")
    lang = (language or "").strip()
    if len(lang) > _MAX_LANG_LEN:
        raise HTTPException(status_code=400, detail="Invalid language")
    return {
        "diarization": dio,
        "language": lang or None,
        "denoise": den,
        "provider_preference": (provider_preference or "").strip() or None,
    }


@router.post("", status_code=202, dependencies=[Depends(user_rate_limit("upload"))])
async def submit_job(
    request: Request,
    file: Annotated[UploadFile, File()],
    diarization_mode: Annotated[str | None, Form()] = None,
    language: Annotated[str | None, Form()] = None,
    denoise: Annotated[str | None, Form()] = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    clean_fillers: Annotated[bool | None, Form()] = None,
    use_dictionary: Annotated[bool | None, Form()] = None,
) -> dict[str, Any]:
    await check_limit(db, user.id, "transcription_minutes")

    try:
        filename = _validate_upload_filename(file.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ext = os.path.splitext(filename)[1].lower()
    if not ext:
        raise HTTPException(status_code=400, detail="Filename has no extension")

    # spool_upload validates the extension against the shared allowlist and
    # streams to a size-bounded 0600 tempfile; we then move it into the job
    # store (data volume) so it survives the request and any client
    # disconnect. Publish the job only after its durable input is in place.
    try:
        with spool_upload(file) as tmp_path:
            size = os.path.getsize(tmp_path)
            params = _clean_params(diarization_mode, language, denoise, None)
            if clean_fillers is not None:
                params["clean_fillers"] = clean_fillers
            if use_dictionary is not None:
                params["use_dictionary"] = use_dictionary
            job_id = new_job_id()
            final_path = job_input_path(job_id, filename)
            # shutil.move, not os.replace: the spool tempfile lives on the
            # container's overlay fs while the job store is a bind mount —
            # os.replace fails with EXDEV there (verified on prod).
            try:
                shutil.move(tmp_path, final_path)
            except OSError:
                final_path.unlink(missing_ok=True)
                raise
    except HTTPException:
        raise
    except OSError as exc:
        logger.exception("Job input storage failed")
        raise HTTPException(status_code=503, detail="Temporary storage unavailable") from exc

    try:
        job = await create_job(
            user.id,
            job_id=job_id,
            input_path=str(final_path),
            input_filename=filename,
            input_size_bytes=size,
            params=params,
        )
    except Exception:
        # A dropped commit acknowledgement need not imply a rollback.
        if await get_job(job_id, user.id) is None:
            final_path.unlink(missing_ok=True)
        raise
    await launch_job(job, request.app.state.transcriber)
    return job_status_payload(job)


@router.get("")
async def list_user_jobs(
    active_only: bool = False,
    user: User = Depends(get_current_user),
) -> list[dict[str, Any]]:
    jobs = await list_jobs(user.id, active_only=active_only)
    return [job_status_payload(job) for job in jobs]


@router.get("/{job_id}")
async def get_job_status(
    job_id: str,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    job = await get_job(job_id, user.id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_status_payload(job)


@router.delete("/{job_id}")
async def cancel_user_job(
    job_id: str,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    payload = await cancel_job(job_id, user.id)
    if payload.get("error") == "not_found":
        raise HTTPException(status_code=404, detail="Job not found")
    return payload


@router.post("/{job_id}/retry", status_code=202)
async def retry_user_job(
    job_id: str,
    request: Request,
    user: User = Depends(get_current_user),
) -> dict[str, Any]:
    try:
        job = await retry_job(job_id, user.id, request.app.state.transcriber)
    except JobNotRetryableError as exc:
        raise HTTPException(status_code=409, detail="Job is not retryable") from exc
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_status_payload(job)
