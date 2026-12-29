"""
Pydantic-модели для WebSocket-сообщений и REST-полезной нагрузки
функции «Живые подсказки» (Live Hints).

Модели описывают формат обмена между клиентом и сервером:
- Клиент → Сервер: AudioChunkMessage, SessionConfigMessage, HintFeedbackMessage
- Сервер → Клиент: TranscriptMessage, HintMessage, ErrorMessage, StatusMessage, FeedbackAckMessage
- REST API: HintTemplate
"""

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


# ─── Клиент → Сервер ───────────────────────────────────────────


class AudioChunkMessage(BaseModel):
    """Аудиочанк, отправляемый клиентом через WebSocket.

    Поля:
        audio_b64: Base64-кодированные аудиоданные (WebM/Opus).
        source: Источник аудио — «mic» (микрофон) или «tab» (вкладка браузера).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["audio_chunk"] = "audio_chunk"
    audio_b64: str
    source: Literal["mic", "tab"]


class LegacyCaptureTiming(BaseModel):
    """Recorded seconds at the WebM recorder's time zero, for the next binary frame only."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["legacy_capture_timing"]
    source: Literal["mic", "tab"]
    origin: float = Field(ge=0, allow_inf_nan=False, strict=True)


class SessionConfigMessage(BaseModel):
    """Конфигурация сессии, отправляемая клиентом при старте.

    Поля:
        template_key: Ключ шаблона подсказок.
        context_text: Дополнительный контекст сессии (необязательный).
        hints_enabled: Генерировать ли подсказки (Live-режим транскрипции
            без подсказок — по выбору пользователя; по умолчанию включены).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["session_config"] = "session_config"
    template_key: str
    context_text: str = ""
    hints_enabled: bool = True
    # Live v2 (pcm_stream_v2) opt-in; absent for legacy clients.
    audio_protocol: Literal["pcm_stream_v2"] | None = None
    # Configured input set for v2 (1=mic, 2=tab); defaults to both.
    sources: list[int] | None = None

    @property
    def source_tags(self) -> list[int]:
        return list(self.sources) if self.sources else [1, 2]


# ─── Клиент → Сервер (Live Advisor) ─────────────────────────────


class HintFeedbackMessage(BaseModel):
    """Feedback от пользователя на подсказку (лайк/дизлайк)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["hint_feedback"] = "hint_feedback"
    hint_id: str
    rating: Literal["like", "dislike"]


# ─── Сервер → Клиент ───────────────────────────────────────────


class TranscriptMessage(BaseModel):
    """Распознанный фрагмент речи, отправляемый сервером клиенту.

    Поля:
        text: Распознанный текст.
        speaker: Кто говорит — «user» (пользователь) или «opponent» (собеседник).
        timestamp: Unix-время получения фрагмента.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["transcript"] = "transcript"
    text: str
    speaker: Literal["user", "opponent"]
    timestamp: float


class TimedTranscriptMessage(TranscriptMessage):
    """A v1 transcript with the decoded audio window in recorded seconds."""

    start: float
    end: float


class HintMessage(BaseModel):
    """Подсказка, сгенерированная сервером для пользователя.

    Поля:
        hint_type: Тип подсказки — «argumentative» или «navigational».
        text: Текст подсказки.
        priority: Приоритет — «high», «medium» или «low».
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["hint"] = "hint"
    hint_type: Literal["argumentative", "navigational", "tactical", "strategic", "warning", "analytical"]
    text: str
    priority: Literal["critical", "high", "medium", "low"]
    hint_id: Optional[str] = None
    rationale: Optional[str] = None


class ErrorMessage(BaseModel):
    """Сообщение об ошибке, отправляемое сервером клиенту.

    Поля:
        code: Код ошибки (строковый идентификатор).
        message: Человекочитаемое описание ошибки.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["error"] = "error"
    code: str
    message: str
    correlation_id: str | None = None


class StatusMessage(BaseModel):
    """Сообщение о текущем статусе обработки.

    Поля:
        status: Текущий статус — «transcribing», «generating_hints», «ready» или «error».
        queues: Глубины очередей пайплайна (recv / process) для индикации backpressure.
        dropped: Сколько аудиочанков было отброшено при переполнении очереди.
        invalid_chunks: Сколько чанков не прошло валидацию длительности/размера.
        accumulators: Текущие размеры накопителей сессии (сегменты, факты и т.д.).
        caps: Конфигурированные пределы очередей и накопителей.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["status"] = "status"
    status: Literal[
        "transcribing", "generating_hints", "ready", "error",
        "silent_chunk", "processing", "backpressure", "invalid_chunk",
    ]
    queues: Optional[dict[str, int]] = None
    dropped: Optional[int] = None
    invalid_chunks: Optional[int] = None
    accumulators: Optional[dict[str, int]] = None
    caps: Optional[dict[str, int]] = None


class FeedbackAckMessage(BaseModel):
    """Подтверждение получения feedback от сервера."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["feedback_ack"] = "feedback_ack"
    hint_id: str
    status: Literal["recorded", "not_found"] = "recorded"


# ─── Live v2 (pcm_stream_v2) ─────────────────────────────────────


class SourceWord(BaseModel):
    """One streaming word; ``n`` is per-source monotonic for the whole session and
    ``start``/``end`` are seconds since the v2 session started."""

    model_config = ConfigDict(extra="forbid")

    n: int
    text: str
    start: float
    end: float


class PreviewMessage(BaseModel):
    """Not-yet-committed words; never persisted and never shown to the LLM."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["preview"] = "preview"
    source: int
    epoch: int
    words: list[SourceWord]
    # pause-commit mode: ``words`` re-reads the source's whole pending buffer, so the client
    # replaces that source's previous draft (and forgets its word numbers) instead of appending;
    # an empty ``words`` list withdraws the draft.
    replace: bool = False


class StreamTranscriptMessage(TranscriptMessage):
    """v2 transcript: the client drops preview words with ``n <= covered_word_n``."""

    source: int
    covered_word_n: int
    start: float
    end: float


class StreamAckMessage(StatusMessage):
    """Positive v2 acknowledgement sent in place of the plain config reply."""

    status: Literal["ready"] = "ready"
    audio_protocols: list[str] = Field(default_factory=lambda: ["pcm_stream_v2"])
    protocol: Literal[2] = 2
    audio_protocol: Literal["pcm_stream_v2"] = "pcm_stream_v2"
    packet_ms: int = 100
    max_packet_samples: int = 1600


class ControlAckMessage(BaseModel):
    """``paused``/``stopped``/``resumed``: sent after the barrier fully drained."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["paused", "stopped", "resumed"]
    epoch: int


class StreamErrorMessage(ErrorMessage):
    """Terminal v2 error: already committed text stays valid, the rest is lost."""

    incomplete: bool = True


# ─── REST API ───────────────────────────────────────────────────


class HintTemplate(BaseModel):
    """Шаблон подсказок, доступный через REST API.

    Поля:
        key: Уникальный ключ шаблона.
        label: Человекочитаемое название шаблона.
        argumentative_prompt: Промпт для генерации аргументативных подсказок.
        navigational_prompt: Промпт для генерации навигационных подсказок.
    """

    model_config = ConfigDict(extra="forbid")

    key: str
    label: str
    argumentative_prompt: str
    navigational_prompt: str
