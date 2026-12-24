"""
Режим ``segments``: обычная транскрибация с таймкодами фраз, без спикеров.

Что проверяется (каждый тест — одно правило режима):
- границы фраз задаёт сегментатор (``hybrid_speech_segments``), и они доходят до
  результата как start/end; спикер у сегментов отсутствует;
- соседние фразы не склеиваются ни до, ни после ASR (у всех ``speaker=None``,
  т.е. «один спикер» — обычные склейки диаризации их бы стёрли);
- куски короче 1 с всё равно уходят соседям (защита от галлюцинаций ASR);
- HF_TOKEN режиму не нужен, в отличие от pyannote/hybrid;
- пустой сегментатор или пустой текст всех фраз → сплошная транскрибация файла
  с предупреждением, а не пустой результат.
"""

import warnings
from unittest.mock import MagicMock, patch

import pytest

from gigaam_transcriber import EmptyAudioError, GigaAMTranscriber, TranscriptionSegment
from gigaam_transcriber.data_models import SpeakerSegment
from routers._helpers import _map_diarization

SPEECH = [(0.0, 2.0), (2.3, 4.0)]


@pytest.fixture
def rig(monkeypatch):
    """Транскрайбер без HF_TOKEN, с моками провайдера и аудиопроцессора."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    transcriber = GigaAMTranscriber(api_key="test-key")
    assert transcriber.hf_token is None

    provider = MagicMock()
    provider.transcribe.return_value = "Сплошной текст"
    processor = MagicMock()
    processor.is_supported_file.return_value = True
    processor.is_video_file.return_value = False
    processor.get_duration.return_value = 10.0
    processor.get_media_info.return_value = {"sample_rate": 16000, "channels": 1}
    transcriber._audio_processor = processor

    with (
        patch("gigaam_transcriber.transcriber.get_asr_provider", return_value=provider),
        patch(
            "gigaam_transcriber.transcriber.hybrid_speech_segments", return_value=SPEECH
        ) as speech,
    ):
        yield transcriber, provider, speech


def _asr_answers(*texts):
    """Провайдер отвечает по одному сегменту на каждый присланный отрезок — тексты по порядку."""

    def answer(path, segment_dicts, language):
        assert len(texts) >= len(segment_dicts), "ASR получила больше отрезков, чем ожидает тест"
        return [
            TranscriptionSegment(
                text=text, start=seg["start"], end=seg["end"], speaker=seg["speaker"]
            )
            for text, seg in zip(texts, segment_dicts, strict=False)
        ]

    return answer


@pytest.fixture
def audio_file(temp_dir):
    path = temp_dir / "speech.wav"
    path.write_bytes(b"fake audio")
    return path


class TestSegmentsModeKeepsPhraseBoundaries:
    def test_each_phrase_keeps_its_own_timecode_and_has_no_speaker(self, rig, audio_file):
        transcriber, provider, speech = rig
        provider.transcribe_segments.side_effect = _asr_answers("Первая фраза", "Вторая фраза")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = transcriber.transcribe(audio_file, diarization="segments")

        # Сегментатор вызван с тем же процессором, что и остальная транскрибация
        speech.assert_called_once_with(audio_file, transcriber._audio_processor)
        # Сплошная транскрипция не запускалась — только запросы по фразам
        provider.transcribe.assert_not_called()
        provider.transcribe_segments.assert_called_once()
        dicts = provider.transcribe_segments.call_args.args[1]
        assert dicts == [
            {"start": 0.0, "end": 2.0, "speaker": None},
            {"start": 2.3, "end": 4.0, "speaker": None},
        ]
        assert [(s.start, s.end, s.speaker, s.text) for s in result.segments] == [
            (0.0, 2.0, None, "Первая фраза"),
            (2.3, 4.0, None, "Вторая фраза"),
        ]
        assert result.text == "Первая фраза Вторая фраза"
        assert result.metadata["synthetic_whole_file"] is False
        assert not [w for w in caught if "HF_TOKEN" in str(w.message)]

    def test_phrases_are_not_glued_even_with_a_sub_second_gap(self, rig, audio_file):
        """Пауза 0.3 с: обычные склейки (1.0 с до ASR, 0.5 с после) соединили бы фразы."""
        transcriber, provider, speech = rig
        speech.return_value = [(0.0, 2.0), (2.3, 3.3), (3.6, 5.0)]
        provider.transcribe_segments.side_effect = _asr_answers("Раз", "Два", "Три")

        result = transcriber.transcribe(audio_file, diarization="segments")

        assert [(s.start, s.end) for s in result.segments] == [(0.0, 2.0), (2.3, 3.3), (3.6, 5.0)]

    def test_pieces_shorter_than_a_second_join_a_neighbour(self, rig, audio_file):
        """Кусок 0.5 с уходит предыдущей фразе — ASR не галлюцинирует на коротких отрезках."""
        transcriber, provider, speech = rig
        speech.return_value = [(0.0, 2.0), (2.3, 2.8), (3.0, 5.0)]
        provider.transcribe_segments.side_effect = _asr_answers("Раз", "Два")

        result = transcriber.transcribe(audio_file, diarization="segments")

        dicts = provider.transcribe_segments.call_args.args[1]
        assert [(d["start"], d["end"]) for d in dicts] == [(0.0, 2.8), (3.0, 5.0)]
        assert len(result.segments) == 2

    def test_phrase_with_empty_text_is_dropped_and_the_rest_keep_their_timecodes(
        self, rig, audio_file
    ):
        transcriber, provider, speech = rig
        speech.return_value = [(0.0, 2.0), (2.3, 4.0), (4.3, 6.0)]
        provider.transcribe_segments.side_effect = _asr_answers("Первая", "  ", "Третья")

        result = transcriber.transcribe(audio_file, diarization="segments")

        assert [(s.start, s.text) for s in result.segments] == [(0.0, "Первая"), (4.3, "Третья")]


class TestSegmentsModeNeedsNoHfToken:
    def test_pyannote_without_token_is_still_downgraded_to_none(self, rig, audio_file):
        """Регресс условия: послабление только для segments, диаризации по-прежнему требуют токен."""
        transcriber, provider, _ = rig
        transcriber._diarization_manager = MagicMock()

        with pytest.warns(UserWarning, match="HF_TOKEN"):
            transcriber.transcribe(audio_file, diarization="pyannote")

        provider.transcribe.assert_called_once()
        provider.transcribe_segments.assert_not_called()


class TestSegmentsModeFallsBackToWholeFile:
    def test_silent_segmenter_transcribes_the_whole_file_with_a_warning(
        self, rig, audio_file, caplog
    ):
        transcriber, provider, speech = rig
        speech.return_value = []

        result = transcriber.transcribe(audio_file, diarization="segments")

        provider.transcribe_segments.assert_not_called()
        provider.transcribe.assert_called_once()
        assert provider.transcribe.call_args.kwargs["diarization"] is False
        assert [(s.start, s.end, s.speaker, s.text) for s in result.segments] == [
            (0.0, 10.0, None, "Сплошной текст"),
        ]
        assert result.metadata["synthetic_whole_file"] is True
        assert "без таймкодов фраз" in caplog.text

    def test_asr_empty_for_every_phrase_transcribes_the_whole_file(self, rig, audio_file, caplog):
        transcriber, provider, _ = rig
        provider.transcribe_segments.side_effect = _asr_answers("", "")

        result = transcriber.transcribe(audio_file, diarization="segments")

        provider.transcribe.assert_called_once()
        assert len(result.segments) == 1
        assert result.text == "Сплошной текст"
        assert "ASR вернул пустой текст для всех фраз" in caplog.text

    def test_fallback_with_no_speech_at_all_raises_empty_audio(self, rig, audio_file):
        transcriber, provider, speech = rig
        speech.return_value = []
        provider.transcribe.return_value = ""

        with pytest.raises(EmptyAudioError):
            transcriber.transcribe(audio_file, diarization="segments")


class TestSegmentsModeWiring:
    @pytest.mark.parametrize(
        ("wire", "backend"),
        [
            ("segments", "segments"),
            ("simple", "hybrid"),
            ("advanced", "pyannote"),
            ("none", "none"),
        ],
    )
    def test_http_vocabulary_maps_to_backend_mode(self, wire, backend):
        assert _map_diarization(wire) == backend

    def test_unknown_mode_still_raises_instead_of_returning_nothing(self, rig, audio_file):
        from gigaam_transcriber.exceptions import DiarizationError

        transcriber, _, _ = rig
        with pytest.raises(DiarizationError, match="segments"):
            transcriber._get_speaker_segments(audio_file, mode="bogus")


class TestSpeakerSegmentWithoutSpeaker:
    def test_none_is_a_valid_speaker(self):
        seg = SpeakerSegment(start=1.0, end=2.5, speaker=None)
        assert seg.speaker is None
        assert seg.duration == 1.5
