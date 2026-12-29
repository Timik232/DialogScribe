"""Queries shared by the private meeting library and library chat."""

from datetime import datetime, timezone
from sqlite3 import Connection as SQLiteConnection
from typing import Annotated, Final

from pydantic import AfterValidator, AwareDatetime, BeforeValidator, Field
from sqlalchemy import DateTime, String, bindparam, event, func, or_, select
from sqlalchemy.dialects.sqlite.aiosqlite import AsyncAdapt_aiosqlite_connection
from sqlalchemy.engine import Dialect, Engine
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import ConnectionPoolEntry
from sqlalchemy.sql import ColumnElement
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.types import TypeDecorator, TypeEngine

from gigaam_transcriber.models import SavedTranscription, SavedTranscriptionTag


def _validate_tags(tags: list[str]) -> list[str]:
    labels = [tag.strip() for tag in tags]
    if any(not label or len(label) > 40 or "\x00" in label for label in labels):
        raise ValueError("Tags must contain 1 to 40 characters")
    if len({label.casefold() for label in labels}) != len(labels):
        raise ValueError("Duplicate tags")
    return sorted(labels, key=str.casefold)


TagList = Annotated[list[str], Field(max_length=20), AfterValidator(_validate_tags)]


def _parse_library_date(value: str | datetime) -> datetime:
    match value:
        case datetime():
            return value
        case str() if len(value) > 10 and value[10] in "Tt ":
            return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        case _:
            raise ValueError("Expected an ISO timestamp with a timezone")


LibraryDate = Annotated[datetime, AwareDatetime, BeforeValidator(_parse_library_date)]

# Include the Cyrillic block explicitly so PostgreSQL's C locale is not a problem.
_CYRILLIC_UPPER: Final = "".join(
    chr(code) for code in range(0x0400, 0x0530) if chr(code).isupper()
)


@event.listens_for(Engine, "connect")
def _register_sqlite_lower(
    connection: SQLiteConnection | AsyncAdapt_aiosqlite_connection,
    _record: ConnectionPoolEntry,
) -> None:
    if isinstance(connection, (SQLiteConnection, AsyncAdapt_aiosqlite_connection)):
        connection.create_function("dialogscribe_lower", 1, str.lower, deterministic=True)


class _LibraryLower(FunctionElement[str]):
    type = String()
    inherit_cache = True


@compiles(_LibraryLower, "sqlite")
def _sqlite_lower(element: _LibraryLower, compiler: SQLCompiler, **kwargs: bool) -> str:
    return f"dialogscribe_lower({compiler.process(element.clauses, **kwargs)})"


@compiles(_LibraryLower)
def _postgres_lower(element: _LibraryLower, compiler: SQLCompiler, **kwargs: bool) -> str:
    text = compiler.process(element.clauses, **kwargs)
    if compiler.dialect.name == "postgresql":
        upper = compiler.render_literal_value(_CYRILLIC_UPPER, String())
        lower = compiler.render_literal_value(_CYRILLIC_UPPER.lower(), String())
        return f"lower(translate({text}, {upper}, {lower}))"
    return f"lower({text})"


class _LibraryDateBound(TypeDecorator[datetime]):
    impl = DateTime
    cache_ok = True

    def load_dialect_impl(self, dialect: Dialect) -> TypeEngine:
        return dialect.type_descriptor(String() if dialect.name == "sqlite" else DateTime())

    def process_bind_param(
        self, value: datetime | None, dialect: Dialect,
    ) -> datetime | str | None:
        # SQLite's server default omits .000000, unlike its ORM inserts. At a
        # whole-second boundary use the shorter prefix to compare both correctly.
        if value is not None and dialect.name == "sqlite":
            return value.isoformat(sep=" ")
        return value


def _naive_utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Library dates must include a timezone")
    try:
        return value.astimezone(timezone.utc).replace(tzinfo=None)
    except OverflowError as exc:
        raise ValueError("Library date is out of range") from exc


def library_conditions(
    user_id: str,
    q: str | None,
    tags: list[str],
    date_from: datetime | None,
    date_to: datetime | None,
) -> list[ColumnElement[bool]]:
    """Build owner-scoped predicates on SavedTranscription; reject invalid date bounds."""
    start = _naive_utc(date_from) if date_from is not None else None
    end = _naive_utc(date_to) if date_to is not None else None
    if start is not None and end is not None and start >= end:
        raise ValueError("date_from must be before date_to")

    conditions: list[ColumnElement[bool]] = [SavedTranscription.user_id == user_id]
    if q := (q or "").strip().lower():
        conditions.append(or_(
            _LibraryLower(SavedTranscription.title).contains(q, autoescape=True),
            _LibraryLower(SavedTranscription.full_text).contains(q, autoescape=True),
        ))
    for key in dict.fromkeys(tag.strip().casefold() for tag in tags):
        conditions.append(select(SavedTranscriptionTag.id).where(
            SavedTranscriptionTag.transcription_id == SavedTranscription.id,
            SavedTranscriptionTag.label_key == key,
        ).exists())
    if start is not None:
        conditions.append(SavedTranscription.created_at >= bindparam(None, start, _LibraryDateBound()))
    if end is not None:
        conditions.append(SavedTranscription.created_at < bindparam(None, end, _LibraryDateBound()))
    return conditions


async def tags_for(db: AsyncSession, ids: list[str]) -> dict[str, list[str]]:
    """Load display labels for IDs from an already-authorized query, in one batch."""
    tags: dict[str, list[str]] = {transcription_id: [] for transcription_id in ids}
    if ids:
        rows = await db.execute(
            select(SavedTranscriptionTag.transcription_id, SavedTranscriptionTag.label)
            .where(SavedTranscriptionTag.transcription_id.in_(ids))
        )
        for transcription_id, label in rows:
            tags[transcription_id].append(label)
        for labels in tags.values():
            labels.sort(key=str.casefold)
    return tags


async def tag_suggestions(db: AsyncSession, user_id: str) -> list[str]:
    """Return one deterministic display label per casefold key in the owner's library."""
    rows = await db.execute(
        select(SavedTranscriptionTag.label_key, func.min(SavedTranscriptionTag.label))
        .join(SavedTranscription, SavedTranscription.id == SavedTranscriptionTag.transcription_id)
        .where(SavedTranscription.user_id == user_id)
        .group_by(SavedTranscriptionTag.label_key)
    )
    return [label for _, label in sorted(rows)]
