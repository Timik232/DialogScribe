"""ASR Provider abstraction layer — base class, enum, factory."""

from __future__ import annotations

import abc
import enum
import logging
from collections.abc import Awaitable
from typing import Any

from .data_models import TranscriptionSegment

logger = logging.getLogger(__name__)


class ASRProvider(str, enum.Enum):
    """Supported ASR backends."""

    LITELLM = "litellm"


# Single source of truth for the default provider: ORM default, factory, settings router and frontend all consume this.
DEFAULT_ASR_PROVIDER: ASRProvider = ASRProvider.LITELLM


class ASRProviderBase(abc.ABC):
    """Abstract base for ASR providers.

    Every concrete provider must implement the four methods below. The
    contract is deliberately dual-mode: implementations may be ``async def``
    (LiteLLM) or plain sync, which is why the declared return types
    are unions of the value and its awaitable — this keeps sync/async
    overrides type-compatible instead of lying about one of them.

    Callers MUST NOT ``await``/call these methods ad hoc. Dispatch goes
    through the operation-owned ``_ProviderSession`` bridge in
    ``transcriber.py`` so that a provider's HTTP client never crosses event
    loops or threads.
    """

    @abc.abstractmethod
    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        diarization: bool = True,
        denoise: bool = False,
    ) -> str | Awaitable[str]:
        """Transcribe a full audio file. Returns transcribed text."""

    @abc.abstractmethod
    def transcribe_raw(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str | None = None,
    ) -> str | Awaitable[str]:
        """Transcribe raw audio bytes (no pre-processing). Returns transcribed text."""

    @abc.abstractmethod
    def transcribe_segments(
        self,
        audio_path: str,
        segments: list[Any],
        language: str | None = None,
    ) -> list[TranscriptionSegment] | Awaitable[list[TranscriptionSegment]]:
        """Transcribe pre-segmented audio."""

    @abc.abstractmethod
    def close(self) -> None | Awaitable[None]:
        """Release HTTP client resources. Must be idempotent (exactly-once)."""


def _create_provider(name: ASRProvider, max_retries: int | None = None) -> ASRProviderBase:
    """Instantiate a concrete provider by enum value (lazy import).

    ``max_retries`` overrides the provider's built-in HTTP retry count; None
    keeps the provider default (3). Live-hints passes its session policy so
    retries have exactly one owner per request.
    """
    if name is ASRProvider.LITELLM:
        from .litellm_client import LiteLLMASRClient

        if max_retries is not None:
            return LiteLLMASRClient(max_retries=max_retries)
        return LiteLLMASRClient()
    raise ValueError(f"Unknown ASR provider: {name!r}")


def get_asr_provider(
    preference: str | None = None,
    max_retries: int | None = None,
) -> ASRProviderBase:
    """Factory: return an ASR provider for *preference*.

    Args:
        preference: Provider name string (``"litellm"``). ``None`` defaults to
            the default provider. Unknown or legacy names (e.g. removed
            providers kept in saved user settings) resolve to the default
            provider with ONE warning log line — never an error.
        max_retries: Optional HTTP retry count forwarded to the provider.

    Returns:
        An :class:`ASRProviderBase` instance ready for use.
    """
    # Resolve preference → enum; unknown/legacy values route to the default
    pref = (preference or DEFAULT_ASR_PROVIDER.value).strip().lower()
    try:
        provider_enum = ASRProvider(pref)
    except ValueError:
        logger.warning("Unknown ASR provider %r, defaulting to %s", preference, DEFAULT_ASR_PROVIDER.value)
        provider_enum = DEFAULT_ASR_PROVIDER

    return _create_provider(provider_enum, max_retries)
