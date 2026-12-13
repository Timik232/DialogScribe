"""
CLI (``gigaam-transcribe``, ``gigaam-batch``) принимает режим ``segments`` — таймкоды фраз без спикеров.

Правила (каждый тест — одно правило):
- обе команды принимают ``--diarize segments`` и передают его транскрайберу как есть
  (CLI говорит на словаре бэкенда, без маппинга);
- режиму не нужен HF_TOKEN: предупреждение о токене печатается только для pyannote/hybrid;
- неизвестное значение по-прежнему отклоняется (exit code 2), не доходя до транскрайбера.
"""

from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("click")  # CLI-зависимость может отсутствовать в тестовом образе

from click.testing import CliRunner  # noqa: E402

from gigaam_transcriber import TranscriptionResult, TranscriptionSegment  # noqa: E402
from gigaam_transcriber.cli import batch, main  # noqa: E402


@pytest.fixture
def no_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.fixture
def audio_file(temp_dir):
    path = temp_dir / "speech.wav"
    path.write_bytes(b"fake audio")
    return path


@pytest.fixture
def fake_transcriber():
    """``GigaAMTranscriber`` подменяется контекст-менеджером с фейковым transcribe/transcribe_batch."""
    result = TranscriptionResult(
        text="Первая Вторая",
        duration=4.0,
        language="ru",
        model_name="stub",
        processing_time=0,
        segments=[
            TranscriptionSegment(text="Первая", start=0.0, end=2.0),
            TranscriptionSegment(text="Вторая", start=2.3, end=4.0),
        ],
    )
    fake = MagicMock()
    fake.transcribe.return_value = result
    fake.transcribe_batch.return_value = [result]
    with patch("gigaam_transcriber.cli.GigaAMTranscriber") as cls:
        cls.return_value.__enter__.return_value = fake
        yield fake


class TestTranscribeCommand:
    def test_segments_mode_is_accepted_without_hf_token_warning(
        self, no_hf_token, audio_file, fake_transcriber
    ):
        result = CliRunner().invoke(main, [str(audio_file), "--diarize", "segments", "--quiet"])

        assert result.exit_code == 0, result.output
        assert fake_transcriber.transcribe.call_args.kwargs["diarization"] == "segments"
        assert "HF_TOKEN" not in result.output
        assert "Первая" in result.output

    @pytest.mark.parametrize("mode", ["pyannote", "hybrid"])
    def test_speaker_modes_still_warn_without_hf_token(
        self, mode, no_hf_token, audio_file, fake_transcriber
    ):
        result = CliRunner().invoke(main, [str(audio_file), "--diarize", mode, "--quiet"])

        assert result.exit_code == 0, result.output
        assert "HF_TOKEN" in result.output

    def test_unknown_mode_is_rejected(self, no_hf_token, audio_file, fake_transcriber):
        result = CliRunner().invoke(main, [str(audio_file), "--diarize", "bogus", "--quiet"])

        assert result.exit_code == 2
        fake_transcriber.transcribe.assert_not_called()


class TestBatchCommand:
    def test_segments_mode_is_accepted(self, no_hf_token, audio_file, fake_transcriber):
        result = CliRunner().invoke(batch, [str(audio_file), "--diarize", "segments"])

        assert result.exit_code == 0, result.output
        assert fake_transcriber.transcribe_batch.call_args.kwargs["diarization"] == "segments"
