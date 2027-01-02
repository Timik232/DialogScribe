"""Транскрипция аудио и видео через LiteLLM.

``none`` возвращает сплошной текст, ``segments`` — фразы с таймкодами.
Для разметки спикеров используйте ``hybrid`` или ``pyannote``.

    with GigaAMTranscriber() as transcriber:
        result = transcriber.transcribe("meeting.mp4", diarization="hybrid")
        result.save("transcript.json", format="json")
"""

__version__ = "0.1.0"
__author__ = "Тимур Комолов"

# Основной класс
from .transcriber import GigaAMTranscriber, create_transcriber

# Структуры данных
from .data_models import (
    DiarizationMode,
    OutputFormat,
    TranscriptionResult,
    TranscriptionSegment,
    WordSegment,
    SpeakerSegment,
)

# Исключения
from .exceptions import (
    TranscriberError,
    AudioTooShortError,
    AudioTooLongError,
    UnsupportedFormatError,
    DiarizationError,
    HFTokenMissingError,
    ModelLoadError,
    AudioProcessingError,
    ASRError,
    FFmpegNotFoundError,
    EmptyAudioError,
    EmptyFileError,
)

# Вспомогательные модули
from .audio_processor import AudioProcessor
from .diarization import DiarizationManager
from .segment_merger import SegmentMerger, MergeConfig, merge_segments
from .formatters import OutputFormatter, TranscriptFormatter, format_output, save_result

__all__ = [
    # Версия
    "__version__",
    # Основной класс
    "GigaAMTranscriber",
    "create_transcriber",
    # Структуры данных
    "DiarizationMode",
    "OutputFormat",
    "TranscriptionResult",
    "TranscriptionSegment",
    "WordSegment",
    "SpeakerSegment",
    # Исключения
    "TranscriberError",
    "AudioTooShortError",
    "AudioTooLongError",
    "UnsupportedFormatError",
    "DiarizationError",
    "HFTokenMissingError",
    "ModelLoadError",
    "AudioProcessingError",
    "ASRError",
    "FFmpegNotFoundError",
    "EmptyAudioError",
    "EmptyFileError",
    # Вспомогательные классы
    "AudioProcessor",
    "DiarizationManager",
    "SegmentMerger",
    "MergeConfig",
    "merge_segments",
    "OutputFormatter",
    "TranscriptFormatter",
    "format_output",
    "save_result",
]


# Удобная функция для быстрого старта
def transcribe(
    input_path: str,
    output_path: str | None = None,
    diarization: DiarizationMode = "none",
    api_key: str | None = None,
    **kwargs,
) -> TranscriptionResult:
    """Распознать файл и при наличии output_path сохранить результат.
    Без api_key используется LITELLM_API_KEY или LLM_API_KEY.
    """
    with GigaAMTranscriber(api_key=api_key, **kwargs) as t:
        return t.transcribe(
            input_path,
            output_path=output_path,
            diarization=diarization,
        )
