import asyncio
import json
import os
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import delete, select, update
from sqlalchemy import func as sa_func
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber.auth import get_current_user
from gigaam_transcriber.clock import local_timestamp
from gigaam_transcriber.database import get_db
from gigaam_transcriber.insights import extract_action_items, generate_suggested_steps
from gigaam_transcriber.library_filters import (
    LibraryDate,
    TagList,
    library_conditions,
    tag_suggestions,
    tags_for,
)
from gigaam_transcriber.limits import check_limit
from gigaam_transcriber.mindmap import generate_mindmap_markdown
from gigaam_transcriber.models import (
    LibraryEmbedding,
    SavedTranscription,
    SavedTranscriptionTag,
    TranscriptVersion,
    User,
)
from gigaam_transcriber.summarizer import LLMClient, generate_summary
from gigaam_transcriber.titles import generate_title
from gigaam_transcriber.usage import track_usage
from routers._helpers import api_error, logger
from routers._persistence import insert_transcript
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

class Highlight(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    label: str = Field(default="", max_length=200)


class EditedTurn(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    text: str
    speaker: str | None = Field(default=None, max_length=200)
    confidence: float | None = Field(default=None, allow_inf_nan=False)


def _marks(items: list[Highlight], duration: float) -> list[dict[str, Any]]:
    for mark in items:
        if mark.start > duration or (mark.end is not None and not mark.start < mark.end <= duration):
            raise HTTPException(422, "Метка вне времени записи или конец не позже начала")
    return [mark.model_dump() for mark in sorted(items, key=lambda mark: mark.start)]


class SaveRequest(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    full_text: str
    segments: list[dict[str, Any]] | None = None
    speaker_names: Mapping[str, Any] | None = None
    duration: float = Field(ge=0, allow_inf_nan=False)
    language: str = "ru"
    highlights: list[Highlight] = Field(default_factory=list, max_length=500)
    clean_fillers: bool | None = None
    use_dictionary: bool | None = None
    tags: TagList = Field(default_factory=list)

    @field_validator("segments")
    @classmethod
    def _valid_text(cls, value):
        if any(not isinstance(segment.get("text"), str) for segment in value or []):
            raise ValueError("Каждая реплика должна содержать текст")
        return value


class TagsRequest(BaseModel):
    tags: TagList


class UpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    full_text: str | None = None
    segments: list[EditedTurn] | None = Field(default=None, min_length=1)
    speaker_names: dict[str, str] | None = None
    highlights: list[Highlight] | None = Field(default=None, max_length=500)
    revision: int | None = Field(default=None, ge=0)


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

def _to_dict(t: SavedTranscription, tags: list[str]) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "tags": tags,
        "full_text": t.full_text,
        "analysis_text": t.analysis_text,
        "analysis_stale": bool(t.analysis_text and t.analysis_revision != t.revision),
        "highlights": t.highlights or [],
        "revision": t.revision or 0,
        "has_original": bool(t.revision),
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


def _to_list_item(t: SavedTranscription, tags: list[str]) -> dict[str, Any]:
    return {
        "id": t.id,
        "title": t.title,
        "tags": tags,
        "duration": t.duration,
        "language": t.language,
        "created_at": t.created_at,
        "updated_at": t.updated_at,
    }


async def _owned_payload(db: AsyncSession, obj: SavedTranscription) -> dict[str, Any]:
    return _to_dict(obj, (await tags_for(db, [obj.id]))[obj.id])


def _add_tags(db: AsyncSession, transcription_id: str, tags: list[str]) -> None:
    if tags:
        db.add_all(
            SavedTranscriptionTag(transcription_id=transcription_id, label=label, label_key=label.casefold())
            for label in tags
        )


def _generate_default_title(duration: float) -> str:
    mins = int(duration) // 60
    secs = int(duration) % 60
    return f"{local_timestamp()} — {mins}m {secs}s"


# ── CRUD endpoints ───────────────────────────────────────────────────

@router.post("/saved-transcriptions", status_code=201)
async def create_transcription(
    body: SaveRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if not body.full_text or not body.full_text.strip():
        raise HTTPException(status_code=422, detail="full_text must not be empty")

    marks = _marks(body.highlights, body.duration)
    _reject_oversized(
        {
            "title": body.title,
            "full_text": body.full_text,
            "segments": body.segments,
            "speaker_names": body.speaker_names,
            **({"highlights": marks} if marks else {}),
        }
    )

    text, segments = body.full_text, _normalize_segments(body.segments)
    original = None
    if segments or body.clean_fillers is not None or body.use_dictionary is not None:
        from gigaam_transcriber.transcript_processing import process_saved_input

        text, segments = await process_saved_input(
            db, _user.id, body.full_text, segments, body.clean_fillers, body.use_dictionary,
        )
        if text != body.full_text or segments != (body.segments or []):
            original = {"full_text": body.full_text, "segments_json": body.segments,
                        "speaker_names": body.speaker_names}
            _reject_oversized({"full_text": text, "segments": segments, "highlights": marks,
                               "speaker_names": body.speaker_names, "title": body.title})
    title = (body.title or "").strip()
    if not title:
        title = await generate_title(text) or _generate_default_title(body.duration)
    obj = SavedTranscription(
        user_id=_user.id,
        title=title,
        full_text=text,
        segments_json=segments,
        highlights=marks,
        speaker_names=body.speaker_names or {},
        duration=body.duration,
        language=body.language,
    )
    await insert_transcript(db, obj, original)
    _add_tags(db, obj.id, body.tags)
    await db.commit()
    await db.refresh(obj)
    return _to_dict(obj, body.tags)


@router.get("/saved-transcriptions")
async def list_transcriptions(
    q: str | None = None,
    limit: int = 50,
    offset: int = 0,
    tag: Annotated[list[str] | None, Query(max_length=20)] = None,
    date_from: LibraryDate | None = None,
    date_to: LibraryDate | None = None,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    try:
        conditions = library_conditions(_user.id, q, tag or [], date_from, date_to)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    count_stmt = select(sa_func.count()).select_from(SavedTranscription).where(*conditions)
    total = (await db.execute(count_stmt)).scalar_one()

    stmt = (select(SavedTranscription).where(*conditions)
            .order_by(SavedTranscription.created_at.desc(), SavedTranscription.id)
            .limit(limit).offset(offset))
    result = await db.execute(stmt)
    rows = result.scalars().all()
    tags = await tags_for(db, [t.id for t in rows])
    items = [_to_list_item(t, tags[t.id]) for t in rows]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


@router.get("/library/tags")
async def list_library_tags(
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, list[str]]:
    return {"tags": await tag_suggestions(db, _user.id)}


@router.get("/saved-transcriptions/{transcription_id}")
async def get_transcription(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db)
    return await _owned_payload(db, obj)


@router.put("/saved-transcriptions/{transcription_id}/tags")
async def replace_transcription_tags(
    transcription_id: str,
    body: TagsRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, list[str]]:
    remove = delete(SavedTranscriptionTag).where(
        SavedTranscriptionTag.transcription_id == transcription_id,
    )
    if db.get_bind().dialect.name == "sqlite":
        # A scoped write takes SQLite's write lock before the ownership read,
        # preventing a concurrent meeting deletion from leaving orphan labels.
        await db.execute(remove.where(select(SavedTranscription.id).where(
            SavedTranscription.id == transcription_id, SavedTranscription.user_id == _user.id,
        ).exists()))
        await _get_owned_transcription(transcription_id, _user, db)
    else:
        await _get_owned_transcription(transcription_id, _user, db, lock=True)
        await db.execute(remove)
    _add_tags(db, transcription_id, body.tags)
    await db.commit()
    return {"tags": body.tags}


@router.put("/saved-transcriptions/{transcription_id}")
async def update_transcription(
    transcription_id: str,
    body: UpdateRequest,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db)
    if body.revision is not None and body.revision != obj.revision:
        raise HTTPException(409, "Запись уже изменена. Откройте свежую версию.")
    changes: dict[str, Any] = {}
    if body.title is not None:
        if not body.title.strip():
            raise HTTPException(422, "Пустой заголовок")
        changes["title"] = body.title.strip()
    if body.segments is not None:
        previous = 0.0
        for turn in body.segments:
            if not turn.text.strip() or not previous <= turn.start <= turn.end <= obj.duration + 0.05:
                raise HTTPException(422, "Проверьте текст, время и порядок реплик")
            previous = turn.start
        changes["segments_json"] = [
            {**turn.model_dump(exclude_none=True), "text": turn.text.strip()} for turn in body.segments
        ]
        changes["full_text"] = " ".join(t["text"] for t in changes["segments_json"])
    elif body.full_text is not None:
        if not body.full_text.strip():
            raise HTTPException(422, "Пустой текст")
        changes["full_text"] = body.full_text
        # A legacy edit cannot map a new body back onto arbitrary timecodes.
        if obj.segments_json and body.full_text != obj.full_text:
            changes["segments_json"] = []
    if body.speaker_names is not None:
        if any(not key.strip() or max(len(key), len(value)) > 200 for key, value in body.speaker_names.items()):
            raise HTTPException(422, "Некорректное имя спикера")
        changes["speaker_names"] = body.speaker_names
    if body.highlights is not None:
        changes["highlights"] = _marks(body.highlights, obj.duration)
    _reject_oversized(changes)
    if all(getattr(obj, key) == value for key, value in changes.items()):
        return await _owned_payload(db, obj)
    revision = obj.revision
    snapshot = {
        "title": obj.title, "full_text": obj.full_text, "segments_json": _normalize_segments(obj.segments_json),
        "speaker_names": obj.speaker_names or {}, "highlights": obj.highlights or [],
    }
    # Conditional write protects overlapping saves even on SQLite.
    written = await db.scalar(
        update(SavedTranscription).where(
            SavedTranscription.id == obj.id, SavedTranscription.user_id == _user.id,
            SavedTranscription.revision == revision,
        ).values(**changes, revision=revision + 1, updated_at=_utcnow()).returning(SavedTranscription.id)
    )
    if not written:
        raise HTTPException(409, "Запись уже изменена. Откройте свежую версию.")
    db.add(TranscriptVersion(transcription_id=obj.id, revision=revision, snapshot=snapshot))
    if revision > 20:
        await db.execute(delete(TranscriptVersion).where(
            TranscriptVersion.transcription_id == obj.id,
            TranscriptVersion.revision > 0, TranscriptVersion.revision <= revision - 20,
        ))
    await db.commit()
    await db.refresh(obj)
    return await _owned_payload(db, obj)


@router.get("/saved-transcriptions/{transcription_id}/versions")
async def list_versions(
    transcription_id: str, _user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
):
    await _get_owned_transcription(transcription_id, _user, db)
    rows = await db.execute(
        select(TranscriptVersion.revision, TranscriptVersion.created_at)
        .where(TranscriptVersion.transcription_id == transcription_id)
        .order_by(TranscriptVersion.revision.desc())
    )
    return [{"revision": v, "created_at": created} for v, created in rows]


@router.get("/saved-transcriptions/{transcription_id}/versions/{revision}")
async def get_version(
    transcription_id: str, revision: int,
    _user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db),
):
    await _get_owned_transcription(transcription_id, _user, db)
    snapshot = await db.scalar(select(TranscriptVersion.snapshot).where(
        TranscriptVersion.transcription_id == transcription_id, TranscriptVersion.revision == revision,
    ))
    if snapshot is None:
        raise HTTPException(404, "Версия не найдена")
    return snapshot


@router.delete("/saved-transcriptions/{transcription_id}", status_code=204)
async def delete_transcription(
    transcription_id: str,
    _user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    obj = await _get_owned_transcription(transcription_id, _user, db, lock=True)
    # SQLite deployments do not necessarily enforce FK cascades.
    await db.execute(delete(LibraryEmbedding).where(LibraryEmbedding.id == obj.id))
    await db.execute(delete(SavedTranscriptionTag).where(SavedTranscriptionTag.transcription_id == obj.id))
    await db.execute(delete(TranscriptVersion).where(TranscriptVersion.transcription_id == obj.id))
    await db.delete(obj)
    await db.commit()
    return None


# ── Analyze endpoint ─────────────────────────────────────────────────

def _analysis_input(obj: SavedTranscription) -> str:
    """Include speaker labels and emphasis, never private marker notes."""
    turns = _normalize_segments(obj.segments_json)
    if not turns or not all(isinstance(s, dict) and isinstance(s.get("text"), str) for s in turns):
        return obj.full_text
    plain = " ".join(s["text"] for s in turns)
    named = "\n".join(f"{s.get('speaker')}: {s['text']}" for s in turns)
    if obj.full_text not in (plain, named):
        # Legacy full-text edits can be newer than the stored segments.
        return obj.full_text
    lines = []
    for turn in turns:
        speaker = turn.get("speaker")
        name = (obj.speaker_names or {}).get(speaker, speaker) if isinstance(speaker, str) else None
        line = f"{name}: {turn['text']}" if name else turn["text"]
        start, end = turn.get("start"), turn.get("end")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)):
            for mark in obj.highlights or []:
                if mark["end"] is None:
                    hit = start <= mark["start"] < end or start == mark["start"] == end
                else:
                    hit = start < mark["end"] and end > mark["start"]
                if hit:
                    line = "[Важно] " + line
                    break
        lines.append(line)
    return "\n".join(lines)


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
        full_text = _analysis_input(obj)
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

        written = await db.scalar(
            update(SavedTranscription).where(
                SavedTranscription.id == transcription_id,
                SavedTranscription.user_id == _user.id,
                SavedTranscription.revision == obj.revision,
            ).values(analysis_text=analysis_text, analysis_revision=obj.revision).returning(SavedTranscription.id)
        )
        if not written:
            raise HTTPException(409, "Расшифровка изменилась во время анализа. Запустите анализ заново.")
        await db.commit()
        await db.refresh(obj)
        await track_usage(db, _user.id, "llm_call", 1.0)
        return await _owned_payload(db, obj)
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
    transcription_id: str, user: User, db: AsyncSession, *, lock: bool = False,
) -> SavedTranscription:
    stmt = select(SavedTranscription).where(
        SavedTranscription.id == transcription_id,
        SavedTranscription.user_id == user.id,
    )
    result = await db.execute(stmt.with_for_update() if lock else stmt)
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
        analysis_text=obj.analysis_text if obj.analysis_revision == obj.revision else None,
        segments_json=_normalize_segments(obj.segments_json),
        speaker_names=obj.speaker_names,
        duration=obj.duration,
        language=obj.language,
        created_at=obj.created_at,
    )
