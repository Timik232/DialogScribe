import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from gigaam_transcriber.asr_provider import DEFAULT_ASR_PROVIDER
from gigaam_transcriber.database import Base


def _utcnow():
    return datetime.utcnow()


def _uuid():
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    username: Mapped[str] = mapped_column(String(30), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(10), nullable=False, default="user")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    approved_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True, default=None)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    reset_token_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    reset_token_expires: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    limits = relationship("UserLimit", back_populates="user", lazy="selectin")
    approver = relationship("User", remote_side=lambda: [User.id], foreign_keys=[approved_by])


class RefreshSession(Base):
    """Server-side state for one issued refresh token (Task 7).

    Keyed by the SHA-256 hex of the JWT ``jti`` claim — raw refresh tokens
    are never persisted. A row is "live" while ``revoked_at`` is NULL and
    ``expires_at`` is in the future; ``rotated_to_hashed_jti`` links a
    rotated token to its successor so a replayed (already-used) token can
    revoke the whole descendant chain.
    """

    __tablename__ = "refresh_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    hashed_jti: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    rotated_to_hashed_jti: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)
    user_agent: Mapped[str | None] = mapped_column(String(255), nullable=True, default=None)
    ip: Mapped[str | None] = mapped_column(String(64), nullable=True, default=None)

    user = relationship("User", backref="refresh_sessions")


class Template(Base):
    __tablename__ = "templates"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    key: Mapped[str] = mapped_column(String(100), nullable=False)
    label: Mapped[str] = mapped_column(String(255), nullable=False)
    emoji: Mapped[str | None] = mapped_column(String(10), nullable=True, default="")
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    user_prompt_template: Mapped[str | None] = mapped_column(Text, nullable=True, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    __table_args__ = (
        UniqueConstraint("user_id", "key", name="uq_templates_user_key"),
    )

    user = relationship("User", backref="templates")


class UsageEvent(Base):
    __tablename__ = "usage_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    value: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    metadata_: Mapped[dict] = mapped_column("metadata", JSON, nullable=True, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, index=True)


class UserLimit(Base):
    __tablename__ = "user_limits"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    limit_type: Mapped[str] = mapped_column(String(50), nullable=False)
    max_value: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    period: Mapped[str] = mapped_column(String(20), nullable=False, default="monthly")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    user = relationship("User", back_populates="limits")


class SavedTranscription(Base):
    __tablename__ = "saved_transcriptions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    full_text: Mapped[str] = mapped_column(Text, nullable=False)
    analysis_text: Mapped[str | None] = mapped_column(Text, nullable=True, default=None)
    analysis_revision: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    revision: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    highlights: Mapped[list | None] = mapped_column(JSON, nullable=True)
    segments_json: Mapped[list] = mapped_column("segments_json", JSON, nullable=True, default=list)
    speaker_names: Mapped[dict] = mapped_column("speaker_names", JSON, nullable=True, default=dict)
    duration: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    language: Mapped[str] = mapped_column(String(10), nullable=False, default="ru")
    share_id: Mapped[str | None] = mapped_column(String(36), nullable=True, unique=True, default=None, index=True)
    # Nullable share lifecycle state: NULL share_expires_at = never expires,
    # NULL share_revoked_at = not revoked. Existing rows keep working because
    # both columns default to NULL (additive migration 009_share_lifecycle).
    share_expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    share_revoked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)

    user = relationship("User", backref="saved_transcriptions")


class LibraryEmbedding(Base):
    """Revision marker; only SQLite keeps its float32 matrix here."""

    __tablename__ = "library_embeddings"

    id: Mapped[str] = mapped_column(
        ForeignKey("saved_transcriptions.id", ondelete="CASCADE"), primary_key=True
    )
    revision: Mapped[int] = mapped_column(Integer)
    encoder: Mapped[str] = mapped_column(Text)
    vectors: Mapped[bytes] = mapped_column(LargeBinary)


class TranscriptVersion(Base):
    """Private snapshot before an edit. Revision zero is never rotated out."""

    __tablename__ = "transcript_versions"
    __table_args__ = (UniqueConstraint("transcription_id", "revision", name="uq_transcript_version"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    transcription_id: Mapped[str] = mapped_column(ForeignKey("saved_transcriptions.id", ondelete="CASCADE"))
    revision: Mapped[int] = mapped_column(Integer)
    snapshot: Mapped[dict] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class SavedTranscriptionTag(Base):
    """Private label; ownership follows the saved transcription."""

    __tablename__ = "saved_transcription_tags"
    __table_args__ = (
        UniqueConstraint("transcription_id", "label_key", name="uq_saved_transcription_tag"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    transcription_id: Mapped[str] = mapped_column(
        ForeignKey("saved_transcriptions.id", ondelete="CASCADE"), nullable=False,
    )
    label: Mapped[str] = mapped_column(String(40), nullable=False)
    # Unicode casefolding may expand a character to several code points.
    label_key: Mapped[str] = mapped_column(Text, nullable=False)


class TranscriptionCheckpoint(Base):
    """Private plan (-1) and acknowledged ASR pieces (0..n-1)."""

    __tablename__ = "transcription_checkpoints"
    __table_args__ = (UniqueConstraint("job_id", "part", name="uq_checkpoint_job_part"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    job_id: Mapped[str] = mapped_column(
        ForeignKey("transcription_jobs.id", ondelete="CASCADE"), nullable=False
    )
    part: Mapped[int] = mapped_column(Integer, nullable=False)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)


class TranscriptionJob(Base):
    """Server-side background transcription job (docs/design/background-jobs.md).

    A job owns its input file on a durable volume for the whole processing
    window: it is created by ``POST /api/jobs``, processed by an asyncio task
    independent of any client connection, and its result is persisted into
    ``saved_transcriptions`` on completion. Clients poll ``GET /api/jobs/{id}``
    — losing the connection (screen off, app killed) no longer loses the work.
    """

    __tablename__ = "transcription_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="queued", index=True
    )
    # free-form stage label for the UI: upload|transcribing|analyzing|done|error|cancelled
    stage: Mapped[str] = mapped_column(String(32), nullable=False, default="upload")
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    params: Mapped[dict] = mapped_column(JSON, nullable=True, default=dict)
    input_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    input_path: Mapped[str] = mapped_column(String(512), nullable=False)
    input_size_bytes: Mapped[int | None] = mapped_column(
        "input_size_bytes", Integer, nullable=True
    )
    result: Mapped[dict | None] = mapped_column("result", JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    saved_transcription_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True, default=None)

    user = relationship("User", backref="transcription_jobs")

    # Terminal states — no further transitions allowed from these.
    TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


class UserSettings(Base):
    __tablename__ = "user_settings"
    transcript_options: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    asr_provider: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        default=DEFAULT_ASR_PROVIDER.value,
        server_default=DEFAULT_ASR_PROVIDER.value,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow, onupdate=_utcnow)
