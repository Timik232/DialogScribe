"""Retrieve only ranked window coordinates from PostgreSQL, never vector columns."""

from dataclasses import dataclass

from sqlalchemy import ColumnElement, String, column, func, literal_column, select, table, text
from sqlalchemy.ext.asyncio import AsyncSession

from .library_index import SemanticQuery
from .models import LibraryEmbedding, SavedTranscriptionTag
from .models import SavedTranscription as Meeting

_CHUNKS = table(
    "library_chunks", column("meeting_id"), column("revision"),
    column("position"), column("embedding"), column("tokens"),
)
_LIMIT = 64


@dataclass(frozen=True, slots=True)
class Hit:
    meeting_id: str
    revision: int
    position: int
    score: float


async def search(
    db: AsyncSession, conditions: list, words: tuple[str, str], query: SemanticQuery | None,
) -> tuple[list[Hit], list[Hit]]:
    c = _CHUNKS.c
    base = (
        select(Meeting.id, Meeting.revision, c.position)
        .join(_CHUNKS, (c.meeting_id == Meeting.id) & (c.revision == Meeting.revision))
        .where(*conditions)
    )
    lexical: list[Hit] = []
    current, previous = words
    if current or previous:
        config = literal_column("'russian'", type_=String())
        combined = " OR ".join(w for w in words if w)
        ts = func.websearch_to_tsquery(config, combined)
        rank: ColumnElement[float] = func.ts_rank(c.tokens, ts)
        if current and previous:
            rank = rank + 2 * func.ts_rank(c.tokens, func.websearch_to_tsquery(config, current))
        per_meeting = func.row_number().over(
            partition_by=Meeting.id, order_by=(rank.desc(), c.position),
        )
        matches = base.add_columns(
            rank.label("score"), Meeting.created_at, per_meeting.label("place"),
        ).where(c.tokens.bool_op("@@")(ts)).subquery()
        m = matches.c
        stmt = (
            select(m.id, m.revision, m.position, m.score)
            .where(m.place <= 3)
            .order_by(m.score.desc(), m.created_at.desc(), m.id, m.position).limit(_LIMIT)
        )
        lexical = [Hit(*row) for row in await db.execute(stmt)]
        # Tags change without a revision bump, so match their live values.
        tag = SavedTranscriptionTag
        matching = select(tag.id).where(
            tag.transcription_id == Meeting.id,
            func.to_tsvector(config, tag.label).bool_op("@@")(ts),
        ).exists()
        tags = (
            select(Meeting.id, Meeting.revision, func.min(c.position))
            .join(_CHUNKS, (c.meeting_id == Meeting.id) & (c.revision == Meeting.revision))
            .where(*conditions, matching).group_by(Meeting.id, Meeting.revision)
            .order_by(Meeting.created_at.desc(), Meeting.id).limit(_LIMIT)
        )
        tagged = {h.meeting_id for h in lexical}
        lexical.extend(Hit(*row, 0.01) for row in await db.execute(tags) if row.id not in tagged)

    semantic: list[Hit] = []
    if query is not None and query.vector.size == 1024:
        await db.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
        distance = c.embedding.op("<=>")(text("CAST(CAST(:vec AS text) AS vector)"))
        stmt = (
            base.join(LibraryEmbedding, LibraryEmbedding.id == Meeting.id)
            .where(LibraryEmbedding.encoder == f"pg2:{query.version}",
                   LibraryEmbedding.revision == Meeting.revision)
            .add_columns(distance).order_by(distance).limit(_LIMIT)
        )
        params = {"vec": str(query.vector.tolist())}
        seen: set[str] = set()
        # Preserve the bare distance ORDER BY for HNSW. If one long meeting
        # saturates a page, refill from distinct meetings with the same scope.
        for _ in range(3):
            page = stmt.where(Meeting.id.not_in(seen)) if seen else stmt
            rows = (await db.execute(page, params)).all()
            counts: dict[str, int] = {}
            for mid, rev, pos, dist in rows:
                if dist >= 1 or counts.get(mid, 0) >= 3:
                    continue
                counts[mid] = counts.get(mid, 0) + 1
                semantic.append(Hit(mid, rev, pos, 1 - dist))
                seen.add(mid)
            if len(rows) < _LIMIT or len(seen) >= 16 or not counts:
                break
    return lexical, semantic
