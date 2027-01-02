"""
Тесты ASR-провайдеров: контракт transcribe_segments, фабрика, легаси-значения.
"""

import asyncio
import logging
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest
import soundfile as sf

from gigaam_transcriber.asr_provider import get_asr_provider
from gigaam_transcriber.exceptions import ASRError
from gigaam_transcriber.litellm_client import LiteLLMASRClient


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "", "   ", "file:///tmp/audio", "https://"])
async def test_invalid_gateway_never_sends_audio_or_key(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("LITELLM_URL", raising=False)
    else:
        monkeypatch.setenv("LITELLM_URL", value)
    post = AsyncMock(return_value=httpx.Response(200, request=httpx.Request("POST", "https://example.org"), json={"text": "x"}))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    client = LiteLLMASRClient()
    try:
        with pytest.raises(ASRError, match="LITELLM_URL"):
            await client.transcribe_raw(b"test", "speech.wav")
        post.assert_not_awaited()
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_provider_uses_configured_gateway_for_http(monkeypatch):
    monkeypatch.setenv("LITELLM_URL", "https://asr.example.org/team/")
    monkeypatch.setenv("LITELLM_MODEL", "test-speech")
    post = AsyncMock(return_value=httpx.Response(200, request=httpx.Request("POST", "https://example.org"), json={"text": "ok"}))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    client = LiteLLMASRClient()
    try:
        assert await client.transcribe_raw(b"sample", "a.wav") == "ok"
        assert post.await_args.args[0] == "https://asr.example.org/team/v1/audio/transcriptions"
        assert post.await_args.kwargs["data"]["model"] == "test-speech"
    finally:
        await client.close()


def _make_litellm_client(text: str = "текст") -> LiteLLMASRClient:
    client = LiteLLMASRClient()

    async def fake_post(files, data):
        return text

    client._post_transcription = fake_post
    return client


def test_litellm_transcribe_segments_accepts_language(tmp_path):
    """Контракт ASRProviderBase: transcribe_segments принимает language."""
    audio_path = tmp_path / "a.wav"
    sf.write(audio_path, np.zeros(32000, dtype="float32"), 16000)
    client = _make_litellm_client()
    segments = [{"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"}]

    result = asyncio.run(client.transcribe_segments(str(audio_path), segments, language="ru"))

    assert result[0].text == "текст"
    assert result[0].speaker == "SPEAKER_00"


def test_unknown_provider_defaults_to_litellm():
    """Неизвестный provider (напр. легаси 'gigaam') маршрутизируется на litellm."""
    provider = get_asr_provider("gigaam")
    try:
        assert isinstance(provider, LiteLLMASRClient)
    finally:
        result = provider.close()
        if asyncio.iscoroutine(result):
            asyncio.run(result)


def test_legacy_mistral_preference_routes_to_litellm(caplog):
    """Легаси 'mistral' из сохранённых настроек → дефолтный провайдер + одно предупреждение."""
    with caplog.at_level(logging.WARNING, logger="gigaam_transcriber.asr_provider"):
        provider = get_asr_provider("mistral")
    try:
        assert isinstance(provider, LiteLLMASRClient)
    finally:
        result = provider.close()
        if asyncio.iscoroutine(result):
            asyncio.run(result)

    warnings = [r.getMessage() for r in caplog.records if r.name == "gigaam_transcriber.asr_provider"]
    assert len(warnings) == 1
    assert "\n" not in warnings[0]
    assert len(warnings[0]) <= 300


def test_litellm_transcribe_segments_slices_audio(tmp_path):
    """Каждый сегмент отправляется отдельным куском аудио, а не весь файл."""
    audio_path = tmp_path / "audio.wav"
    sf.write(audio_path, np.zeros(16000, dtype="float32"), 16000)

    client = LiteLLMASRClient()
    posted_sizes: list[int] = []

    async def fake_post(files, data):
        posted_sizes.append(len(files["file"][1]))
        return "seg"

    client._post_transcription = fake_post

    segments = [
        {"start": 0.0, "end": 0.5, "speaker": "A"},
        {"start": 0.0, "end": 1.0, "speaker": "B"},
    ]
    result = asyncio.run(client.transcribe_segments(str(audio_path), segments, language="ru"))

    assert [seg.text for seg in result] == ["seg", "seg"]
    assert len(posted_sizes) == 2
    assert posted_sizes[0] < posted_sizes[1]
