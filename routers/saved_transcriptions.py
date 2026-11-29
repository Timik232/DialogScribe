import asyncio
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import func as sa_func
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.auth import get_current_user
from gigaam_transcriber.database import get_db
from gigaam_transcriber.insights import extract_action_items, generate_suggested_steps
from gigaam_transcriber.limits import check_limit
from gigaam_transcriber.mindmap import generate_mindmap_markdown
from gigaam_transcriber.models import SavedTranscription, User
from gigaam_transcriber.summarizer import LLMClient, generate_summary
from gigaam_transcriber.titles import generate_title
from gigaam_transcriber.usage import track_usage
from routers._helpers import api_error, logger
from routers.correlation import get_correlation_id

router = APIRouter(prefix="/api", tags=["saved-transcriptions"])

llm_client = LLMClient()

MAX_SAVED_PAYLOAD_MB = int(os.getenv("MAX_SAVED_PAYLOAD_MB", "5"))
MAX_SAVED_PAYLOAD_BYTES = MAX_SAVED_PAYLOAD_MB * 1024 * 1024

_SHARE_NOT_FOUND = "Shared transcription not found"


def _payload_size_bytes(payload: Mapping[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8"))


def _reject_oversized(payload: Mapping[str, Any]) -> None:
    if _payload_size_bytes(payload) > MAX_SAVED_PAYLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Payload too large. Maximum allowed is {MAX_SAVED_PAYLOAD_MB}MB",
        )


def _utcnow() -> datetime:
    return datetime.utcnow()


def _to_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def _share_unavailable(obj: SavedTranscription | None, now: datetime | None = None) -> bool:
    if obj is None:
        return True
    current = now or _utcnow()
    if obj.share_revoked_at is not None:
        return True
    return obj.share_expires_at is not None and obj.share_expires_at <= current


def _ensure_llm() -> None:
    if not llm_client.config.api_key:
        raise HTTPException(status_code=503, detail="LLM_API_KEY not configured")


# ── Segments schema normalization ───────────────────────────────────


def _normalize_segments(value: Any) -> list[Any]:
    """Normalize a stored/legacy segments payload to the canonical list schema.

    Legacy rows may hold dict shapes (empty {}, index-keyed {"0": ...}, or
    {"segments": [...]}); every read path funnels through this helper so
    clients always receive a list, with no data loss. The write path stores
    the canonical list only.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, Mapping):
        if not value:
            return []
        inner = value.get("segments") if "segments" in value else None
        if isinstance(inner, list):
            return inner
        if all(str(k).isdigit() for k in value):
            return [value[k] for k in sorted(value, key=int)]
        return [dict(value)]
    if isinstance(value, Sequence):
        return list(value)
    return [value]


# ── Pydantic schemas ────────────────────────────────────────────────

class SaveRequest(BaseModel):
    title: str | None = None
    full_text: str
    segments: Sequence[Any] | None = None
    speaker_names: Mapping[str, Any] | None = None
    duration: float
    language: str = "ru"


class UpdateRequest(BaseModel):
    title: str | None = None
    full_text: str | None = None


class TranscriptionResponse(BaseModel):
    id: str
    title: str
    full_text: str
    analysis_text: str | None = None
    segments_json: list | None
    speaker_names: Mapping[str, Any] | None
    duration: float
    language: str
    share_id: str | None
    share_expires_at: datetime | None = None
    share_revoked_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class TranscriptionListItem(BaseModel):
    id: str
    title: str
    duration: float
    language: str
    created_at: datetime
    updated_at: datetime


class ShareResponse(BaseModel):
    share_id: str
    share_url: str
    share_expires_at: datetime | None = None
    share_revoked_at: datetime | None = None


class ShareExpiryRequest(BaseModel):
    expires_at: datetime | None = None
    duration_seconds: int | None = None

    @field_validator("duration_seconds")
    @classmethod
    def _positive_duration(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("duration_seconds must be >= 1")
        return v


class PublicShareResponse(BaseModel):
    title: str
    full_text: str
    analysis_text: str | None = None
    segments_json: list | Mapping[str, Any] | None = None
    speaker_names: Mapping[str, Any] | None
    duration: float
    language: str
    created_at: datetime


# ── Helpers ──────────────────────────────────────────────────────────

def _to_dict(t: SavedTranscription) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "full_text": t.full_text,
        "analysis_text": t.analysis_text,
        "segments_json": _normalize_segments(t.segments_json),
        "speaker_names": t.speaker_names,
        "duration": t.duration,
        "language": t.language,
        "share_id": t.share_id,
        "share_expires_at": t.share_expires_at,
        "share_revoked_at": t.share_revoked_at,
        "created_at": t.created_at,
        "updated_at": t.updated_at,
    }


def _to_list_item(t: SavedTranscription) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "duration": t.duration,
        "language": t.language,
        "created_at": t.created_at,
        "updated_at": t.updated_at,
    }


def _display_tz() -> tzinfo:
    """Time zone for dates shown to users: the server and the DB run in UTC, a bare
    ``utcnow()`` in a title is 3 h off for MSK (and shows the previous day after 00:00)."""
    name = os.environ.get("APP_TIMEZONE", "Europe/Moscow").strip()
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError):
        logger.warning("APP_TIMEZONE %r is not a valid IANA zone, using UTC", name)
        return timezone.utc


def _generate_default_title(duration: float) -> str:
    now = datetime.now(_display_tz())
    mins = int(duration) // 60
    secs = int(duration) % 60
    return f"{now.strftime('%d.%m.%Y %H:%M')} — {mins}m {secs}s"


# ── CRUD endpoints ───────────────────────────────────────────────────

@router.post("/saved-transcriptions", status_code=201)
async def create_transcription(
    body: SaveRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not body.full_text or not body.full_text.strip():
        raise HTTPException(status_code=422, detail="full_text must not be empty")

    # Явный заголовок пользователь выбрал сам — уважаем его; иначе LLM
    # формулирует суть диалога, а при недоступности LLM — дефолт с датой.
    title = (body.title or "").strip()
    if not title:
        title = await generate_title(body.full_text) or _generate_default_title(body.duration)
    _reject_oversized(
        {
            "title": title,
            "full_text": body.full_text,
            "segments": body.segments,
            "speaker_names": body.speaker_names,
        }
    )

    obj = SavedTranscription(
        user_id=_user.id,
        title=title,
        full_text=body.full_text,
        segments_json=_normalize_segments(body.segments),
        speaker_names=body.speaker_names or {},
        duration=body.duration,
        language=body.language,
    )
    db.add(obj)
    await db.flush()
    await db.commit()
    await db.refresh(obj)
    return _to_dict(obj)


@router.get("/saved-transcriptions")
async def list_transcriptions(
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    base = select(SavedTranscription).where(
        SavedTranscription.user_id == _user.id,
    )

    if q:
        base = base.where(
            sa_func.lower(SavedTranscription.title).like(f"%{q.lower()}%")
            | sa_func.lower(SavedTranscription.full_text).like(f"%{q.lower()}%")
        )

    count_stmt = select(sa_func.count()).select_from(base.subquery())
    total = (await db.execute(count_stmt)).scalar_one()

    stmt = base.order_by(SavedTranscription.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(stmt)
    rows = result.scalars().all()
    items = [_to_list_item(t) for t in rows]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/saved-transcriptions/{transcription_id}")
async def get_transcription(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.id == transcription_id,
            SavedTranscription.user_id == _user.id,
        )
    )
    obj = result.scalar_one_or_none()
    if not obj:
        raise HTTPException(status_code=404, detail="Transcription not found")
    return _to_dict(obj)


@router.put("/saved-transcriptions/{transcription_id}")
async def update_transcription(
    transcription_id: str,
    body: UpdateRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.id == transcription_id,
            SavedTranscription.user_id == _user.id,
        )
    )
    obj = result.scalar_one_or_none()
    if not obj:
        raise HTTPException(status_code=404, detail="Transcription not found")

    incoming: dict[str, Any] = {}
    if body.title is not None:
        incoming["title"] = body.title
    if body.full_text is not None:
        incoming["full_text"] = body.full_text
    _reject_oversized(incoming)

    if body.title is not None:
        obj.title = body.title
    if body.full_text is not None:
        obj.full_text = body.full_text
    obj.updated_at = datetime.utcnow()

    await db.commit()
    await db.refresh(obj)
    return _to_dict(obj)


@router.delete("/saved-transcriptions/{transcription_id}", status_code=204)
async def delete_transcription(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.id == transcription_id,
            SavedTranscription.user_id == _user.id,
        )
    )
    obj = result.scalar_one_or_none()
    if not obj:
        raise HTTPException(status_code=404, detail="Transcription not found")

    await db.delete(obj)
    await db.commit()
    return None


# ── Analyze endpoint ─────────────────────────────────────────────────

@router.post("/saved-transcriptions/{transcription_id}/analyze")
async def analyze_transcription(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    _ensure_llm()
    await check_limit(db, _user.id, "llm_call")

    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.id == transcription_id,
            SavedTranscription.user_id == _user.id,
        )
    )
    obj = result.scalar_one_or_none()
    if not obj:
        raise HTTPException(status_code=404, detail="Transcription not found")

    if not obj.full_text or not obj.full_text.strip():
        raise HTTPException(status_code=400, detail="Transcription has no text to analyze")

    try:
        full_text = obj.full_text
        summary_md = await generate_summary(full_text, "general", llm_client)
        mindmap_md = await asyncio.to_thread(generate_mindmap_markdown, full_text, llm_client)
        insights = await asyncio.to_thread(extract_action_items, full_text, llm_client)
        steps = await asyncio.to_thread(generate_suggested_steps, full_text, llm_client)

        insights_parts = []
        if insights.get("action_items"):
            insights_parts.append(
                "## Задачи\n"
                + "\n".join(f"- {item}" for item in insights["action_items"])
            )
        if insights.get("decisions"):
            insights_parts.append(
                "## Решения\n"
                + "\n".join(f"- {item}" for item in insights["decisions"])
            )
        insights_text = "\n\n".join(insights_parts) if insights_parts else "Нет данных"

        if steps.get("suggested_steps"):
            steps_text = "\n".join(
                f"{i + 1}. {step}" for i, step in enumerate(steps["suggested_steps"])
            )
        else:
            steps_text = "Нет данных"

        analysis_text = (
            f"# Сводка\n{summary_md}\n\n"
            f"# Интеллект-карта\n{mindmap_md}\n\n"
            f"# Задачи и решения\n{insights_text}\n\n"
            f"# Предлагаемые шаги\n{steps_text}"
        )

        obj.analysis_text = analysis_text
        await db.commit()
        await db.refresh(obj)
        await track_usage(db, _user.id, "llm_call", 1.0)
        return _to_dict(obj)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise api_error(502, "upstream_unavailable", "Upstream LLM provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Analysis failed (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc


# ── Share endpoints ──────────────────────────────────────────────────

async def _get_owned_transcription(
    transcription_id: str, user: User, db: AsyncSession
) -> SavedTranscription:
    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.id == transcription_id,
            SavedTranscription.user_id == user.id,
        )
    )
    obj = result.scalar_one_or_none()
    if not obj:
        # 404 (not 403) so other users' resource existence is never leaked
        raise HTTPException(status_code=404, detail="Transcription not found")
    return obj


def _share_response(obj: SavedTranscription) -> ShareResponse:
    return ShareResponse(
        share_id=obj.share_id or "",
        share_url=f"/share/{obj.share_id}",
        share_expires_at=obj.share_expires_at,
        share_revoked_at=obj.share_revoked_at,
    )


@router.post("/saved-transcriptions/{transcription_id}/share")
async def create_share(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db)

    if not obj.share_id:
        obj.share_id = str(uuid.uuid4())
    # Re-issuing a share on a revoked link re-activates it; a configured
    # expiry is intentionally preserved as explicit owner state.
    obj.share_revoked_at = None
    await db.commit()
    return _share_response(obj)


@router.delete("/saved-transcriptions/{transcription_id}/share")
async def revoke_share(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db)

    obj.share_id = None
    obj.share_expires_at = None
    obj.share_revoked_at = None
    await db.commit()
    return {"detail": "Share revoked"}


@router.post("/saved-transcriptions/{transcription_id}/share/revoke")
async def soft_revoke_share(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Mark the link revoked (public access stops) but keep the share_id."""
    obj = await _get_owned_transcription(transcription_id, _user, db)

    if not obj.share_id:
        raise HTTPException(status_code=404, detail="Transcription not found")
    if obj.share_revoked_at is None:
        obj.share_revoked_at = _utcnow()
    await db.commit()
    return _share_response(obj)


@router.post("/saved-transcriptions/{transcription_id}/share/unrevoke")
async def unrevoke_share(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db)

    if not obj.share_id:
        raise HTTPException(status_code=404, detail="Transcription not found")
    obj.share_revoked_at = None
    await db.commit()
    return _share_response(obj)


@router.put("/saved-transcriptions/{transcription_id}/share/expiry")
async def set_share_expiry(
    transcription_id: str,
    body: ShareExpiryRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Set share expiry from an ISO datetime or a duration in seconds.

    Both fields empty clears the expiry (share never expires).
    """
    obj = await _get_owned_transcription(transcription_id, _user, db)

    if not obj.share_id:
        raise HTTPException(status_code=404, detail="Transcription not found")

    if body.expires_at is not None and body.duration_seconds is not None:
        raise HTTPException(
            status_code=422, detail="Provide either expires_at or duration_seconds, not both"
        )

    if body.expires_at is not None:
        expires_at = _to_naive_utc(body.expires_at)
        if expires_at <= _utcnow():
            raise HTTPException(status_code=422, detail="expires_at must be in the future")
        obj.share_expires_at = expires_at
    elif body.duration_seconds is not None:
        obj.share_expires_at = _utcnow() + timedelta(seconds=body.duration_seconds)
    else:
        obj.share_expires_at = None
    await db.commit()
    return _share_response(obj)


# ── Public share endpoint (NO AUTH) ─────────────────────────────────

@router.get("/share/{share_id}")
async def get_shared_transcription(
    share_id: str,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(SavedTranscription).where(
            SavedTranscription.share_id == share_id,
        )
    )
    obj = result.scalar_one_or_none()
    # Unknown, revoked and expired links are indistinguishable on purpose:
    # the exact same 404 shape is returned so share existence is never leaked.
    if _share_unavailable(obj):
        raise HTTPException(status_code=404, detail=_SHARE_NOT_FOUND)

    return PublicShareResponse(
        title=obj.title,
        full_text=obj.full_text,
        analysis_text=obj.analysis_text,
        segments_json=_normalize_segments(obj.segments_json),
        speaker_names=obj.speaker_names,
        duration=obj.duration,
        language=obj.language,
        created_at=obj.created_at,
    )
