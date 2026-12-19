"""
Тесты ASR-провайдеров: контракт transcribe_segments, фабрика, легаси-значения.
"""

import asyncio
import logging

import numpy as np
import soundfile as sf

from gigaam_transcriber.asr_provider import get_asr_provider
from gigaam_transcriber.litellm_client import LiteLLMASRClient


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
