"""Versioned library vectors. Only a configured private TEI socket may receive text."""

import logging
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import anyio
import httpx
import numpy as np
from numpy.typing import NDArray
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .models import LibraryEmbedding
from .models import SavedTranscription as Meeting

logger = logging.getLogger(__name__)
WINDOW = 1100
STEP = WINDOW - 160
_BATCH = 8
Matrix = NDArray[np.float32]
Sessions = async_sessionmaker[AsyncSession]


def windows(text: str) -> Iterator[tuple[int, str]]:
    for offset in range(0, len(text), STEP):
        part = text[offset:offset + WINDOW]
        if part.strip():
            yield offset, part
        if offset + WINDOW >= len(text):
            break


def enabled() -> bool:
    return bool(os.getenv("LIBRARY_TEI_SOCKET") and os.getenv("LIBRARY_EMBEDDING_MODEL"))


class EncoderError(Exception):
    """TEI did not return usable vectors for the configured model."""


@dataclass(frozen=True, slots=True)
class Encoder:
    client: httpx.AsyncClient
    version: str

    async def embed(self, texts: list[str]) -> Matrix:
        response = await self.client.post(
            "/embed", json={"inputs": texts, "normalize": True, "truncate": False}
        )
        response.raise_for_status()
        try:
            data = np.asarray(response.json(), dtype="<f4")
        except (ValueError, TypeError, OverflowError) as exc:
            raise EncoderError from exc
        if data.ndim != 2 or len(data) != len(texts) or not 0 < data.shape[1] <= 8192:
            raise EncoderError
        if not np.allclose(np.linalg.norm(data, axis=1), 1, atol=0.01):
            raise EncoderError
        return data


@asynccontextmanager
async def _encoder() -> AsyncIterator[Encoder]:
    model = os.environ["LIBRARY_EMBEDDING_MODEL"]
    transport = httpx.AsyncHTTPTransport(uds=os.environ["LIBRARY_TEI_SOCKET"], trust_env=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://tei", timeout=5, trust_env=False
    ) as client:
        info = await client.get("/info")
        info.raise_for_status()
        payload = info.json()
        if not isinstance(payload, dict) or payload.get("model_id") != model:
            raise EncoderError
        yield Encoder(client, f"v1:{WINDOW}:{STEP}:{model}:{payload.get('model_sha')}")


@dataclass(frozen=True, slots=True)
class SemanticQuery:
    version: str
    vector: Matrix

    def scores(self, raw: bytes | None, count: int) -> list[float]:
        if not raw or len(raw) != count * self.vector.nbytes:
            return [0.0] * count
        matrix = np.frombuffer(raw, dtype="<f4").reshape(count, -1)
        return [float(score) for score in np.einsum("ij,j->i", matrix, self.vector)]


async def semantic_query(question: str) -> SemanticQuery | None:
    if not enabled():
        return None
    try:
        with anyio.fail_after(5):
            async with _encoder() as encoder:
                return SemanticQuery(encoder.version, (await encoder.embed([question]))[0])
    except (httpx.HTTPError, TimeoutError, EncoderError, ValueError) as exc:
        logger.warning("Library search using keywords only (%s)", type(exc).__name__)
        return None


async def _index_text(encoder: Encoder, text: str, width: int | None) -> bytes:
    chunks = [part for _, part in windows(text)]
    vectors = bytearray()
    for start in range(0, len(chunks), _BATCH):
        data = await encoder.embed(chunks[start:start + _BATCH])
        if width is None:
            width = data.shape[1]
        if data.shape[1] != width:
            raise EncoderError
        vectors.extend(data.tobytes())
    return bytes(vectors)


async def pg_ready(db: AsyncSession) -> bool:
    if db.get_bind().dialect.name != "postgresql":
        return False
    return bool(await db.scalar(text("SELECT to_regclass('library_chunks') IS NOT NULL")))


async def _store_chunks(
    db: AsyncSession, meeting: Meeting, vectors: bytes,
) -> None:
    parts = list(windows(meeting.full_text))
    if len(vectors) != len(parts) * 1024 * 4:
        raise EncoderError
    await db.execute(text("DELETE FROM library_chunks WHERE meeting_id=:id"), {"id": meeting.id})
    matrix = np.frombuffer(vectors, dtype="<f4").reshape(-1, 1024)
    speakers = " ".join(str(s) for s in (meeting.speaker_names or {}).values())
    insert = text("""
        INSERT INTO library_chunks (meeting_id, revision, position, embedding, tokens)
        VALUES (:id, :rev, :pos, CAST(CAST(:vector AS text) AS vector),
            setweight(to_tsvector('russian', :meta), 'B') ||
            setweight(to_tsvector('russian', :part), 'A'))
    """)
    for start in range(0, len(parts), 32):
        await db.execute(insert, [
            {"id": meeting.id, "rev": meeting.revision, "pos": pos,
             "vector": str(matrix[i].tolist()), "meta": f"{meeting.title} {speakers}", "part": part}
            for i, (pos, part) in enumerate(parts[start:start + 32], start)
        ])


async def refresh_index(sessions: Sessions) -> None:
    """Scan only missing/stale rows. Never hold a DB connection during inference."""
    if not enabled():
        return
    async with sessions() as db:
        postgres = db.get_bind().dialect.name == "postgresql"
        if postgres and not await pg_ready(db):
            logger.warning("Missing library_chunks: provision pgvector before enabling indexing")
            return
    async with _encoder() as encoder:
        version = f"pg2:{encoder.version}" if postgres else encoder.version
        pending = (
            select(Meeting.id, Meeting.revision, Meeting.full_text)
            .outerjoin(LibraryEmbedding, LibraryEmbedding.id == Meeting.id)
            .where(
                LibraryEmbedding.id.is_(None)
                | (LibraryEmbedding.revision != Meeting.revision)
                | (LibraryEmbedding.encoder != version)
            )
            .order_by(Meeting.id)
            .limit(1)
        )
        after = None
        while True:
            async with sessions() as db:
                stmt = pending if after is None else pending.where(Meeting.id > after)
                row = (await db.execute(stmt)).first()
            if row is None:
                return
            after = row.id
            try:
                with anyio.fail_after(180):
                    vectors = await _index_text(encoder, row.full_text, 1024 if postgres else None)
            except (EncoderError, TimeoutError, ValueError, httpx.TimeoutException) as exc:
                logger.warning("Skipping a transcript for this pass (%s)", type(exc).__name__)
                continue
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code not in (400, 413, 422):
                    raise
                logger.warning("Encoder rejected a transcript (%s)", exc.response.status_code)
                continue
            async with sessions.begin() as db:
                if not postgres:
                    # SQLite ignores FOR UPDATE. Reserve the writer before rechecking
                    # existence so a concurrent delete cannot leave an orphan.
                    await db.execute(text("BEGIN IMMEDIATE"))
                current = await db.get(Meeting, row.id, with_for_update=True)
                if current is not None and current.revision == row.revision:
                    if postgres:
                        await _store_chunks(db, current, vectors)
                    await db.merge(LibraryEmbedding(
                        id=row.id, revision=current.revision, encoder=version,
                        vectors=b"" if postgres else vectors,
                    ))


async def run_indexer(sessions: Sessions) -> None:
    while True:
        try:
            await refresh_index(sessions)
        except (httpx.HTTPError, EncoderError, SQLAlchemyError, ValueError, OSError) as exc:
            logger.warning("Library index refresh failed (%s)", type(exc).__name__)
        await anyio.sleep(60)
