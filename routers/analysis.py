import asyncio
import os
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gigaam_transcriber import summary_jobs
from gigaam_transcriber.auth import get_current_user
from gigaam_transcriber.chat import chat_with_transcript
from gigaam_transcriber.database import get_db
from gigaam_transcriber.insights import (
    extract_action_items,
    generate_suggested_steps,
)
from gigaam_transcriber.library_chat import ask, retrieve
from gigaam_transcriber.library_filters import LibraryDate, TagList, library_conditions
from gigaam_transcriber.limits import check_limit
from gigaam_transcriber.mindmap import generate_mindmap_markdown
from gigaam_transcriber.models import SavedTranscription, User
from gigaam_transcriber.rate_limit import user_rate_limit
from gigaam_transcriber.summarizer import (
    LLMClient,
    SummaryContextError,
    SummaryIncompleteError,
    generate_summary,
    get_available_models,
    resolve_summary_prompt,
)
from gigaam_transcriber.summarizer import _generate_summary_compute as compute_summary
from gigaam_transcriber.usage import track_usage
from routers._helpers import api_error, logger
from routers.correlation import get_correlation_id

router = APIRouter(prefix="/api", tags=["analysis"])

llm_client = LLMClient()

MAX_CHAT_CONTEXT_CHARS = 2_000_000
MAX_CHAT_MESSAGE_CHARS = 32_768
MAX_CHAT_MESSAGES = 200
MAX_MODEL_NAME_CHARS = 100


class SummaryRequest(BaseModel):
    text: str
    model: str | None = None
    template_key: str = "general"


class SummaryJobStatus(BaseModel):
    id: str
    status: str
    cancel_requested: bool = False
    stage: str
    progress: float
    chunks_done: int
    chunks_total: int
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict | None = None
    error: dict | None = None


class MindmapRequest(BaseModel):
    text: str
    model: str | None = None


class InsightsRequest(BaseModel):
    text: str
    model: str | None = None
    include_action_items: bool = True
    include_suggested_steps: bool = True


class ChatMessage(BaseModel):
    role: str = Field(max_length=64)
    content: str = Field(max_length=MAX_CHAT_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    text: str = Field(max_length=MAX_CHAT_CONTEXT_CHARS)
    model: str | None = Field(default=None, max_length=MAX_MODEL_NAME_CHARS)
    messages: list[ChatMessage] = Field(max_length=MAX_CHAT_MESSAGES)


class LibraryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class LibraryQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    model: str | None = Field(default=None, max_length=MAX_MODEL_NAME_CHARS)
    history: list[LibraryMessage] = Field(default_factory=list, max_length=8)
    q: str | None = Field(default=None, max_length=500)
    tags: TagList = Field(default_factory=list)
    date_from: LibraryDate | None = None
    date_to: LibraryDate | None = None


def _ensure_llm() -> None:
    if not llm_client.config.api_key:
        raise HTTPException(
            status_code=503,
            detail="LLM_API_KEY not configured",
        )


def _validate_chat_model(model: str | None) -> None:
    if model is None:
        return
    if not model.strip() or model != model.strip():
        raise HTTPException(status_code=400, detail="Invalid model identifier")
    allowed = get_available_models()
    if model not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' is not available on this server",
        )


@router.post("/summary")
async def post_summary(
    body: SummaryRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _ensure_llm()
    await check_limit(db, user.id, "llm_call")

    try:
        md_result = await generate_summary(body.text, body.template_key, llm_client, model=body.model)
        await track_usage(db, user.id, "llm_call", 1.0)
        return {"summary_markdown": md_result}
    except SummaryIncompleteError as exc:
        logger.warning("Summary generation incomplete (correlation_id=%s): %s", get_correlation_id(), exc)
        raise api_error(502, "upstream_incomplete", str(exc)) from exc
    except SummaryContextError as exc:
        raise api_error(413, "upstream_context_exceeded", str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise api_error(502, "upstream_unavailable", "Upstream LLM provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Summary generation failed (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc


@router.post("/summary/jobs", status_code=202, response_model=SummaryJobStatus)
async def post_summary_job(
    body: SummaryRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Start summary generation in the background and return at once.

    Same input as ``POST /api/summary``; the result is fetched by polling
    ``GET /api/summary/jobs/{job_id}``. Nothing is stored beyond the job's
    own lifetime (``SUMMARY_JOB_TTL_S``), and nothing is written to the
    saved transcriptions.
    """
    _ensure_llm()
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty")
    await check_limit(db, user.id, "llm_call")

    try:
        system_prompt = await resolve_summary_prompt(body.template_key, db, user.id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        job = summary_jobs.create_summary_job(
            user.id,
            body.text,
            system_prompt,
            model=body.model,
            llm_client=llm_client,
            compute=compute_summary,
        )
    except summary_jobs.SummaryJobLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    return summary_jobs.job_payload(job)


def _load_summary_job(job_id: str, user: User) -> summary_jobs.SummaryJob:
    job = summary_jobs.get_job(job_id, user.id)
    if job is None:
        raise HTTPException(status_code=404, detail="Summary job not found")
    return job


@router.get("/summary/jobs/{job_id}", response_model=SummaryJobStatus)
async def get_summary_job(
    job_id: str,
    user: User = Depends(get_current_user),
) -> dict:
    return summary_jobs.job_payload(_load_summary_job(job_id, user))


@router.delete("/summary/jobs/{job_id}", response_model=SummaryJobStatus)
async def cancel_summary_job(
    job_id: str,
    user: User = Depends(get_current_user),
) -> dict:
    """Cancel between LLM calls; the in-flight call is allowed to finish."""
    return summary_jobs.request_cancel(_load_summary_job(job_id, user))


@router.post("/mindmap")
async def post_mindmap(
    body: MindmapRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _ensure_llm()
    await check_limit(db, user.id, "llm_call")

    try:
        md_result = await asyncio.to_thread(
            generate_mindmap_markdown, body.text, llm_client, model=body.model
        )
        await track_usage(db, user.id, "llm_call", 1.0)
        return {"mindmap_markdown": md_result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise api_error(502, "upstream_unavailable", "Upstream LLM provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Mindmap generation failed (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc


@router.post("/insights")
async def post_insights(
    body: InsightsRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _ensure_llm()
    await check_limit(db, user.id, "llm_call")

    result: dict = {}

    try:
        if body.include_action_items:
            result.update(
                await asyncio.to_thread(
                    extract_action_items, body.text, llm_client, model=body.model
                )
            )
        if body.include_suggested_steps:
            result.update(
                await asyncio.to_thread(
                    generate_suggested_steps, body.text, llm_client, model=body.model
                )
            )
        await track_usage(db, user.id, "llm_call", 1.0)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise api_error(502, "upstream_unavailable", "Upstream LLM provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Insights extraction failed (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc


@router.post("/library/chat", dependencies=[Depends(user_rate_limit("chat"))])
async def library_chat(
    body: LibraryQuestion,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _validate_chat_model(body.model)
    user_id = user.id
    # Previous answers can quote meetings that have since been edited or removed.
    history = [m.model_dump() for m in body.history if m.role == "user"]
    scope = (body.q, body.tags, body.date_from, body.date_to)
    try:
        conditions = library_conditions(user_id, *scope)
    except ValueError as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    count, passages = await retrieve(db, conditions, body.question, history)
    if not passages:
        return {"meeting_count": count, "sources": [], "answer": "По этим условиям нет расшифровок для ответа."}
    _ensure_llm()
    await check_limit(db, user_id, "llm_call")
    # Release the read transaction while the model is working.
    await db.commit()
    try:
        result = await asyncio.to_thread(ask, llm_client, body.question, history, passages, count, model=body.model)
    except Exception as exc:
        logger.error("Library chat failed: %s (%s)", type(exc).__name__, get_correlation_id())
        raise api_error(502, "upstream_unavailable", "Не удалось получить ответ модели.") from None
    expected = {p.meeting_id: p.revision for p in passages}
    current = await db.execute(
        select(SavedTranscription.id, SavedTranscription.revision).where(
            *conditions, SavedTranscription.id.in_(expected)
        )
    )
    if dict(current.all()) != expected:
        raise HTTPException(409, "Список источников изменился. Повторите вопрос.")
    await track_usage(db, user_id, "llm_call", 1.0, {"type": "library_chat"})
    return {**result, "meeting_count": count}


@router.post("/chat", dependencies=[Depends(user_rate_limit("chat"))])
async def post_chat(
    body: ChatRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _validate_chat_model(body.model)
    _ensure_llm()
    await check_limit(db, user.id, "llm_call")

    if not body.messages:
        raise HTTPException(status_code=400, detail="messages must not be empty")

    try:
        result = await asyncio.to_thread(
            chat_with_transcript,
            text=body.text,
            messages=[m.model_dump() for m in body.messages],
            model=body.model,
            llm_client=llm_client,
        )
        await track_usage(db, user.id, "llm_call", 1.0, {"type": "chat"})
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConnectionError as exc:
        raise api_error(502, "upstream_unavailable", "Upstream LLM provider is unavailable") from exc
    except Exception as exc:
        logger.exception("Chat failed (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc


# Модели, развёрнутые на собственном инференсе (пометка «локальная» в UI).
# Список можно переопределить через env. По умолчанию — стабильный алиас
# `timur_model` (группа LiteLLM, которую можно переподключить на другой бэкенд
# одной правкой в LiteLLM, не трогая приложение), а не имя конкретной реализации.
LOCAL_LLM_MODELS = {
    m.strip()
    for m in os.getenv("LOCAL_LLM_MODELS", "timur_model").split(",")
    if m.strip()
}


@router.get("/models")
def get_models(_user: User = Depends(get_current_user)) -> dict:
    try:
        models = get_available_models()
        return {
            "models": [
                {"id": m, "name": m, "local": m in LOCAL_LLM_MODELS}
                for m in models
            ]
        }
    except Exception as exc:
        logger.exception("Failed to list models (correlation_id=%s)", get_correlation_id())
        raise api_error(500, "internal_error", "Internal server error") from exc
