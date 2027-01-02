"""LiteLLM ASR client — talks to an OpenAI-compatible /v1/audio/transcriptions endpoint."""

from __future__ import annotations

import asyncio
import importlib
import io
import logging
import os
import threading
from typing import TYPE_CHECKING, Any

import httpx

from .asr_provider import ASRProviderBase, gateway_url
from .data_models import TranscriptionSegment
from .exceptions import ASRError

if TYPE_CHECKING:
    from .checkpoints import JobCheckpoint

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "gigaamv3-generation"
_MAX_RETRIES = 3
_TIMEOUT_SEC = 300.0


class LiteLLMASRClient(ASRProviderBase):
    """Async ASR client with event-loop-scoped ``httpx.AsyncClient`` ownership.

    A single ``httpx.AsyncClient`` must never be used from two event loops or
    threads. This client therefore keeps one AsyncClient *per running event
    loop* (keyed by the loop object, which is strongly referenced by the
    registry so its ``id()`` cannot be recycled while the entry lives). The
    default client created in ``__init__`` is claimed by the first loop that
    performs I/O; any other loop gets a fresh client. ``close()`` closes every
    owned client exactly once and makes the provider refuse further work.
    """

    def __init__(
        self, max_retries: int | None = None, *, base_url: str | None = None,
        model: str | None = None, api_key: str | None = None,
    ) -> None:
        self._base_url = gateway_url(base_url)
        self._model = model or os.getenv("LITELLM_MODEL", _DEFAULT_MODEL)
        self._api_key = api_key if api_key is not None else (
            os.getenv("LITELLM_API_KEY") or os.getenv("LLM_API_KEY", "")
        )
        self._client = httpx.AsyncClient(timeout=_TIMEOUT_SEC)
        self._client_loop_id: int | None = None
        self._loop_clients: dict[int, tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}
        self._retired_clients: list[httpx.AsyncClient] = []
        self._clients_lock = threading.Lock()
        self._closed = False
        self._max_retries = _MAX_RETRIES if max_retries is None else max(0, int(max_retries))

    def _ensure_open(self) -> None:
        if self._closed:
            raise ASRError("LiteLLM ASR client is closed")

    def _prune_dead_loops_locked(self) -> None:
        for key in [k for k, (loop, _c) in self._loop_clients.items() if loop.is_closed()]:
            _loop, client = self._loop_clients.pop(key)
            # The loop is closed, so aclose() cannot be awaited on the owning
            # loop; retire the client for a best-effort close in close().
            self._retired_clients.append(client)
            if client is self._client:
                # The default client is bound to a dead loop: replace it with a
                # fresh, unclaimed one so a future loop cannot inherit it.
                self._client_loop_id = None
                self._client = httpx.AsyncClient(timeout=_TIMEOUT_SEC)
                logger.debug("LiteLLM: pruned default client of a closed event loop")

    def _current_client(self) -> httpx.AsyncClient:
        """Return the AsyncClient owned by the currently running event loop."""
        self._ensure_open()
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        with self._clients_lock:
            self._prune_dead_loops_locked()
            entry = self._loop_clients.get(loop_id)
            if entry is not None and entry[0] is loop:
                return entry[1]
            if entry is not None:
                del self._loop_clients[loop_id]
            if self._client_loop_id is None:
                self._client_loop_id = loop_id
                self._loop_clients[loop_id] = (loop, self._client)
                return self._client
            client = httpx.AsyncClient(timeout=_TIMEOUT_SEC)
            self._loop_clients[loop_id] = (loop, client)
            return client

    async def close(self) -> None:
        """Close every loop-scoped client. Exactly-once; failures are logged, not raised."""
        with self._clients_lock:
            if self._closed:
                return
            self._closed = True
            entries = list(self._loop_clients.values())
            self._loop_clients.clear()
            default_claimed = self._client_loop_id is not None
            self._client_loop_id = None
        clients = [client for _loop, client in entries]
        if not default_claimed:
            clients.append(self._client)
        clients.extend(self._retired_clients)
        self._retired_clients.clear()
        for client in clients:
            try:
                await client.aclose()
            except Exception as exc:
                logger.debug("LiteLLM: failed closing loop-scoped client: %s", exc)

    async def _post_transcription(
        self,
        files: dict[str, tuple[str, bytes, str]],
        data: dict[str, Any],
        *,
        retry: bool = True,
        checkpoint: JobCheckpoint | None = None,
    ) -> str:
        self._ensure_open()
        try:
            endpoint = httpx.URL(self._base_url)
        except httpx.InvalidURL:
            raise ASRError("Некорректный LITELLM_URL") from None
        if (endpoint.scheme not in ("http", "https") or not endpoint.host
                or endpoint.userinfo or endpoint.query or endpoint.fragment):
            raise ASRError("Задайте LITELLM_URL: базовый HTTP(S)-адрес шлюза ASR")
        client = self._current_client()
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        url = f"{self._base_url}/v1/audio/transcriptions"

        max_retries = self._max_retries if retry else 0
        for attempt in range(max_retries + 1):
            if attempt and checkpoint is not None:
                await checkpoint.retrying()
            try:
                response = await client.post(
                    url, headers=headers, files=files, data=data,
                )
                response.raise_for_status()
            except httpx.TimeoutException as exc:
                if attempt == max_retries:
                    raise ASRError(
                        f"LiteLLM ASR timeout after {max_retries} retries", cause=exc,
                    ) from exc
                backoff = min(1.0 * (2.0 ** attempt), 10.0)
                logger.warning(
                    "LiteLLM timeout (attempt %d/%d), retry in %.1fs",
                    attempt + 1, max_retries, backoff,
                )
                await asyncio.sleep(backoff)
                continue
            except httpx.HTTPStatusError as exc:
                # 502/504 — транзиентные сбои шлюза/бэкенда под нагрузкой
                # (наблюдались у triton-адаптера при батчах сегментов);
                # без ретрая один 502 убивал весь прогон диаризации.
                if exc.response.status_code in (429, 502, 503, 504) and attempt < max_retries:
                    backoff = min(1.0 * (2.0 ** attempt), 10.0)
                    logger.warning(
                        "LiteLLM status %d (attempt %d/%d), retry in %.1fs",
                        exc.response.status_code, attempt + 1, max_retries, backoff,
                    )
                    await asyncio.sleep(backoff)
                    continue
                raise ASRError(
                    f"LiteLLM HTTP {exc.response.status_code}",
                    cause=exc,
                ) from exc
            except httpx.RequestError as exc:
                if attempt == max_retries:
                    raise ASRError(
                        f"LiteLLM request error after {max_retries} retries", cause=exc,
                    ) from exc
                backoff = min(1.0 * (2.0 ** attempt), 10.0)
                logger.warning(
                    "LiteLLM request error (attempt %d/%d), retry in %.1fs: %s",
                    attempt + 1, max_retries, backoff, exc,
                )
                await asyncio.sleep(backoff)
                continue

            try:
                payload = response.json()
            except ValueError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("text"), str):
                return payload["text"]
            if attempt == max_retries:
                raise ASRError("LiteLLM ASR: некорректный ответ, ожидалось строковое поле text")
            logger.warning("LiteLLM ASR: некорректный ответ, повтор %d/%d", attempt + 1, max_retries)
            await asyncio.sleep(min(2.0 ** attempt, 10.0))

        raise ASRError("LiteLLM ASR: exhausted retries")

    async def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        diarization: bool = True,
        denoise: bool = False,
        *,
        checkpoint: JobCheckpoint | None = None,
    ) -> str:
        self._ensure_open()
        with open(audio_path, "rb") as f:
            raw = f.read()

        ext = audio_path.rsplit(".", 1)[-1] if "." in audio_path else "wav"
        files = {"file": (f"audio.{ext}", raw, "application/octet-stream")}
        data: dict[str, Any] = {"model": self._model}
        if language:
            data["language"] = language

        if checkpoint is not None:
            return await self._post_transcription(files, data, checkpoint=checkpoint)
        return await self._post_transcription(files, data)

    async def transcribe_raw(
        self,
        audio_bytes: bytes,
        filename: str,
        language: str | None = None,
    ) -> str:
        self._ensure_open()
        ext = filename.rsplit(".", 1)[-1] if "." in filename else "wav"
        files = {"file": (filename, audio_bytes, f"audio/{ext}")}
        data: dict[str, Any] = {"model": self._model}
        if language:
            data["language"] = language

        return await self._post_transcription(files, data)

    async def transcribe_segments(
        self,
        audio_path: str,
        segments: list[Any],
        language: str | None = None,
        *,
        checkpoint: JobCheckpoint | None = None,
    ) -> list[TranscriptionSegment]:
        self._ensure_open()
        sf = importlib.import_module("soundfile")

        audio, sr = sf.read(audio_path, always_2d=False)
        if getattr(audio, "ndim", 1) > 1:
            audio = audio.mean(axis=1)

        results: list[TranscriptionSegment] = []
        recovery_available = self._max_retries > 0
        for index, seg in enumerate(segments):
            if isinstance(seg, dict):
                start = float(seg.get("start", 0.0))
                end = float(seg.get("end", 0.0))
                speaker = seg.get("speaker")
            elif isinstance(seg, (list, tuple)) and len(seg) >= 2:
                start = float(seg[0])
                end = float(seg[1])
                speaker = seg[2] if len(seg) > 2 else None
            else:
                raise ValueError(f"Invalid segment format: {seg!r}")

            if checkpoint is not None and index in checkpoint.texts:
                results.append(TranscriptionSegment(checkpoint.texts[index], start, end, speaker))
                continue
            segment_audio = audio[int(start * sr):int(end * sr)]
            if getattr(segment_audio, "size", 0) == 0:
                if checkpoint is not None:
                    await checkpoint.record(index, "")
                results.append(
                    TranscriptionSegment(text="", start=start, end=end, speaker=speaker),
                )
                continue

            buffer = io.BytesIO()
            sf.write(buffer, segment_audio, sr, format="WAV")
            files = {"file": ("audio.wav", buffer.getvalue(), "application/octet-stream")}
            data: dict[str, Any] = {"model": self._model}
            if language:
                data["language"] = language

            if checkpoint is not None:
                await checkpoint.before_request()
            try:
                text = await self._post_transcription(
                    files, data, **({"checkpoint": checkpoint} if checkpoint is not None else {}),
                )
            except ASRError as exc:
                cause = exc.cause
                gateway_failure = (
                    isinstance(cause, httpx.HTTPStatusError)
                    and cause.response.status_code in (502, 503, 504)
                )
                if not recovery_available or not (
                    gateway_failure or isinstance(cause, httpx.ConnectError)
                ):
                    raise
                # One grace period per recording, not another retry loop per turn.
                recovery_available = False
                logger.warning("ASR недоступен на %.2f–%.2f с, последний повтор через 15 с", start, end)
                if checkpoint is not None:
                    await checkpoint.retrying()
                await asyncio.sleep(15)
                if checkpoint is not None:
                    await checkpoint.before_request()
                text = await self._post_transcription(files, data, retry=False)
            if checkpoint is not None:
                await checkpoint.record(index, text)
            results.append(
                TranscriptionSegment(text=text, start=start, end=end, speaker=speaker),
            )

        return results
