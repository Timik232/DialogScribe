"""ASR Provider abstraction layer — base class, enum, factory."""

from __future__ import annotations

import abc
import enum
import logging
import os
from collections.abc import Awaitable
from typing import Any

from .data_models import TranscriptionSegment

logger = logging.getLogger(__name__)


class ASRProvider(str, enum.Enum):
    """Supported ASR backends."""

    LITELLM = "litellm"


# Single source of truth for the default provider: ORM default, factory, settings router and frontend all consume this.
DEFAULT_ASR_PROVIDER: ASRProvider = ASRProvider.LITELLM


def gateway_url(override: str | None = None) -> str:
    return (override if override is not None else os.getenv("LITELLM_URL", "")).strip().rstrip("/")


class ASRProviderBase(abc.ABC):
    """Sync and async ASR providers share one interface.

    Dispatch through ``_ProviderSession`` so the HTTP client stays on its owning loop.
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


def _create_provider(
    name: ASRProvider, max_retries: int | None = None, *,
    base_url: str | None = None, model: str | None = None, api_key: str | None = None,
) -> ASRProviderBase:
    """Instantiate a concrete provider by enum value (lazy import).

    ``max_retries`` overrides the provider's built-in HTTP retry count; None
    keeps the provider default (3). Live-hints passes its session policy so
    retries have exactly one owner per request.
    """
    if name is ASRProvider.LITELLM:
        from .litellm_client import LiteLLMASRClient

        return LiteLLMASRClient(
            max_retries=max_retries, base_url=base_url, model=model, api_key=api_key,
        )
    raise ValueError(f"Unknown ASR provider: {name!r}")


def get_asr_provider(
    preference: str | None = None,
    max_retries: int | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> ASRProviderBase:
    """Create the requested provider. Unknown or legacy names fall back to the default with a warning."""
    # Resolve preference → enum; unknown/legacy values route to the default
    pref = (preference or DEFAULT_ASR_PROVIDER.value).strip().lower()
    try:
        provider_enum = ASRProvider(pref)
    except ValueError:
        logger.warning("Unknown ASR provider %r, defaulting to %s", preference, DEFAULT_ASR_PROVIDER.value)
        provider_enum = DEFAULT_ASR_PROVIDER

    return _create_provider(provider_enum, max_retries, base_url=base_url, model=model, api_key=api_key)
