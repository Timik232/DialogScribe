import asyncio
import logging
import os
import tempfile
import time
from typing import TypeVar

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.asr_provider import DEFAULT_ASR_PROVIDER, ASRProvider, _create_provider
from gigaam_transcriber.auth import get_current_user
from gigaam_transcriber.database import get_db
from gigaam_transcriber.models import User, UserSettings
from gigaam_transcriber.transcript_processing import (
    AmbiguousDictionaryError,
    TranscriptOptions,
    TranscriptOutputLimitError,
    load_transcript_options,
    process_transcript,
    validate_dictionary,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/settings", tags=["settings"])

_MAX_TRANSCRIPT_REQUEST_BYTES = 5 * 1024 * 1024
_RequestBody = TypeVar("_RequestBody", bound=BaseModel)


class PreviewSegment(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True, allow_inf_nan=False)

    text: str = Field(max_length=250_000)
    start: float
    end: float


class TranscriptPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    segments: list[PreviewSegment] = Field(max_length=10_000)
    clean_fillers: StrictBool
    use_dictionary: StrictBool


async def _read_transcript_request(request: Request, schema: type[_RequestBody]) -> _RequestBody:
    # Default validation errors include rejected input. Don't echo transcript
    # excerpts or dictionary entries in errors.
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_TRANSCRIPT_REQUEST_BYTES:
            raise HTTPException(status_code=413, detail="Transcript settings request is too large.")
        body.extend(chunk)
    try:
        return schema.model_validate_json(body)
    except ValidationError:
        raise HTTPException(status_code=422, detail="Invalid transcript settings request.") from None


@router.get("/transcript", response_model=TranscriptOptions)
async def get_transcript_settings(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TranscriptOptions:
    return await load_transcript_options(db, user.id)


@router.put("/transcript", response_model=TranscriptOptions)
async def put_transcript_settings(
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TranscriptOptions:
    options = await _read_transcript_request(request, TranscriptOptions)
    try:
        validate_dictionary(options.terms)
    except AmbiguousDictionaryError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None

    settings = await db.scalar(select(UserSettings).where(UserSettings.user_id == user.id))
    if settings is None:
        settings = UserSettings(user_id=user.id)
        db.add(settings)
    settings.transcript_options = options.model_dump()
    try:
        await db.commit()
    except SQLAlchemyError:
        # A failed write's bound parameters can contain the entire dictionary.
        raise HTTPException(status_code=503, detail="Transcript settings could not be saved.") from None
    return options


@router.post("/transcript/preview")
async def preview_transcript(
    request: Request,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    body = await _read_transcript_request(request, TranscriptPreviewRequest)
    if sum(len(segment.text) for segment in body.segments) > 250_000:
        raise HTTPException(status_code=413, detail="Transcript preview is too large.")
    options = await load_transcript_options(db, user.id) if body.use_dictionary else TranscriptOptions()
    segments = [segment.model_dump() for segment in body.segments]
    try:
        _, preview = process_transcript(
            " ".join(segment.text for segment in body.segments), segments, options,
            body.clean_fillers, body.use_dictionary,
        )
    except TranscriptOutputLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    return {"segments": preview}


class ASRProviderRequest(BaseModel):
    provider: ASRProvider


class ASRProviderResponse(BaseModel):
    provider: ASRProvider


@router.get("/asr-provider", response_model=ASRProviderResponse)
async def get_asr_provider(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(UserSettings).where(UserSettings.user_id == user.id)
    )
    settings = result.scalar_one_or_none()

    if settings is None:
        return ASRProviderResponse(provider=DEFAULT_ASR_PROVIDER)

    try:
        stored = ASRProvider(settings.asr_provider)
    except ValueError:
        # Legacy/removed provider value in saved settings: fall back to the
        # default with ONE warning line — never an error on settings load.
        logger.warning(
            "Unknown ASR provider %r in saved settings, using default %s",
            settings.asr_provider,
            DEFAULT_ASR_PROVIDER.value,
        )
        stored = DEFAULT_ASR_PROVIDER
    return ASRProviderResponse(provider=stored)


@router.put("/asr-provider", response_model=ASRProviderResponse)
async def set_asr_provider(
    body: ASRProviderRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(UserSettings).where(UserSettings.user_id == user.id)
    )
    settings = result.scalar_one_or_none()

    if settings is None:
        settings = UserSettings(user_id=user.id, asr_provider=body.provider.value)
        db.add(settings)
    else:
        settings.asr_provider = body.provider.value

    await db.flush()
    await db.commit()

    try:
        stored = ASRProvider(settings.asr_provider)
    except ValueError:
        stored = body.provider
    return ASRProviderResponse(provider=stored)


async def _close_provider(provider) -> None:
    if provider is None or not hasattr(provider, "close"):
        return
    try:
        if asyncio.iscoroutinefunction(provider.close):
            await provider.close()
        else:
            provider.close()
    except Exception:
        pass


async def _probe_provider(provider, test_path: str) -> tuple[bool, int]:
    if asyncio.iscoroutinefunction(provider.transcribe):
        text = await provider.transcribe(test_path)
    else:
        text = await asyncio.to_thread(provider.transcribe, test_path)
    return isinstance(text, str), len(text) if isinstance(text, str) else 0


@router.get("/asr-test")
async def asr_test(user: User = Depends(get_current_user)):
    """Test each ASR provider independently with a 1s silence WAV."""
    sr = 16000
    audio = np.zeros(int(sr * 1.0), dtype="float32")
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, sr)
    test_path = tmp.name

    results = {}

    for provider_enum in ASRProvider:
        provider = None
        start = time.monotonic()
        try:
            provider = _create_provider(provider_enum)
            ok, text_len = await _probe_provider(provider, test_path)
            results[provider_enum.value] = {
                "ok": ok,
                "text_len": text_len,
                "elapsed": f"{time.monotonic() - start:.1f}s",
                "error": None,
            }
        except Exception as exc:
            results[provider_enum.value] = {
                "ok": False,
                "text_len": 0,
                "elapsed": f"{time.monotonic() - start:.1f}s",
                "error": str(exc),
            }
        finally:
            await _close_provider(provider)

    try:
        os.unlink(test_path)
    except OSError:
        pass

    return results
