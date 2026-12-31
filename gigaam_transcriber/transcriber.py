"""
Основной класс GigaAMTranscriber — фасад для работы с LiteLLM ASR-шлюзом.

Обеспечивает:
- Транскрипцию аудио и видео файлов любой длительности
- Опциональную диаризацию спикеров
- Различные форматы вывода
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import logging
import math
import os
import shutil
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Union

from .asr_provider import get_asr_provider
from .audio_processor import AudioProcessor
from .data_models import (
    DiarizationMode,
    OutputFormat,
    SpeakerSegment,
    TranscriptionResult,
    TranscriptionSegment,
)
from .diarization import (
    DiarizationManager,
    HybridDiarization,
    release_diarization_models,
)
from .exceptions import (
    DiarizationError,
    EmptyAudioError,
    EmptyFileError,
    UnsupportedFormatError,
)
from .formatters import save_result
from .segment_merger import MergeConfig, SegmentMerger
from .segmentation import hybrid_speech_segments

if TYPE_CHECKING:
    from .checkpoints import JobCheckpoint

logger = logging.getLogger(__name__)

def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        logger.warning("Некорректное %s=%r, используется значение по умолчанию %d", name, raw, default)
        return default


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        logger.warning("Некорректное %s=%r, используется значение по умолчанию %s", name, raw, default)
        return default
    if value < minimum:
        logger.warning("%s=%r ниже минимума %s, используется минимум", name, raw, minimum)
        return minimum
    return value


# ASR-бэкенд (LiteLLM → triton-openai-adapter) принимает файлы до 25 MiB —
# это ~819 c WAV 16kHz-mono (32 КБ/с). Порог чанкования 600 c держит
# одиночный запрос ≤ 19.2 МБ (запас до лимита), чанк 300 c — ≤ 9.6 МБ.
CHUNK_THRESHOLD_SEC = _env_float("TRANSCRIPTION_CHUNK_THRESHOLD_SEC", 600.0, minimum=1.0)
CHUNK_DURATION_SEC = _env_float("TRANSCRIPTION_CHUNK_DURATION_SEC", 300.0, minimum=1.0)

_TRANSCRIPTION_MAX_CONCURRENT_DEFAULT = 2
_CHUNK_CONCURRENCY_DEFAULT = 3

class _TranscriptionLimiter:
    """Process-wide bound on concurrent transcription work.

    Every ``GigaAMTranscriber.transcribe`` operation acquires one slot for its
    whole duration, so concurrent requests × chunk workers can no longer
    explode into an unbounded number of GPU/ASR jobs.
    """

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self._sem = threading.BoundedSemaphore(self.limit)
        self._lock = threading.Lock()
        self._active = 0
        self._peak = 0

    @contextlib.contextmanager
    def slot(self):
        self._sem.acquire()
        try:
            with self._lock:
                self._active += 1
                self._peak = max(self._peak, self._active)
            try:
                yield
            finally:
                with self._lock:
                    self._active -= 1
        finally:
            self._sem.release()

    def stats(self) -> tuple[int, int]:
        """(active, peak) slot usage — observability for tests/evidence."""
        with self._lock:
            return self._active, self._peak

    def reset_stats(self) -> None:
        with self._lock:
            self._active = 0
            self._peak = 0


_TRANSCRIPTION_LIMITER = _TranscriptionLimiter(
    _env_int("TRANSCRIPTION_MAX_CONCURRENT", _TRANSCRIPTION_MAX_CONCURRENT_DEFAULT),
)
ASR_CHUNK_CONCURRENCY = _env_int("ASR_CHUNK_CONCURRENCY", _CHUNK_CONCURRENCY_DEFAULT)


class _ProviderSession:
    """Sync↔async bridge owning ONE provider for ONE transcription operation.

    Contract (fixes CQ-H2 — the shared AsyncClient crossing loops/threads):

    - Async-native providers (LiteLLM) execute every method on a single
      dedicated event loop owned by this session. That loop is the only place
      the provider's ``httpx.AsyncClient`` is created, used and closed, so a
      client never crosses loops or worker threads.
    - Sync providers are called directly on the calling thread, and via
      ``asyncio.to_thread`` when reached through async dispatch.
    - Chunk fan-out runs under a bounded semaphore (async providers) or a
      bounded ThreadPoolExecutor (sync providers); result order is preserved.
    - ``close()`` runs exactly once — even on failure or cancellation — and
      swallows provider close errors so the original error survives.
    """

    def __init__(self, provider: Any, checkpoint: JobCheckpoint | None = None) -> None:
        self._provider = provider
        self.checkpoint = checkpoint
        self._is_async = inspect.iscoroutinefunction(getattr(provider, "transcribe", None))
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._cancelled = threading.Event()
        self._closed = False

    def __enter__(self) -> "_ProviderSession":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._loop is None:
            loop = asyncio.new_event_loop()
            thread = threading.Thread(
                target=loop.run_forever,
                name="asr-provider-loop",
                daemon=True,
            )
            thread.start()
            self._loop, self._loop_thread = loop, thread
        return self._loop

    def _run_coro(self, coro: Any) -> Any:
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result()
        except concurrent.futures.CancelledError as exc:
            raise asyncio.CancelledError() from exc
        except BaseException:
            self._cancelled.set()
            raise

    def call(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        """Invoke a provider method synchronously from any thread."""
        method = getattr(self._provider, method_name)
        if self._is_async:
            return self._run_coro(method(*args, **kwargs))
        result = method(*args, **kwargs)
        if asyncio.iscoroutine(result):
            return self._run_coro(result)
        return result

    def gather(
        self,
        method_name: str,
        arg_sets: List[tuple[Any, ...]],
        *,
        kwargs: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
    ) -> List[Any]:
        """Run one provider method over many argument sets; order preserved."""
        kwargs = kwargs or {}
        if not arg_sets:
            return []
        limit = max(1, int(limit if limit is not None else ASR_CHUNK_CONCURRENCY))
        if not self._is_async:
            method = getattr(self._provider, method_name)
            with ThreadPoolExecutor(
                max_workers=limit, thread_name_prefix="asr-chunk",
            ) as executor:
                futures = [executor.submit(method, *args, **kwargs) for args in arg_sets]
                return [future.result() for future in futures]
        return self._run_coro(self._gather_async(method_name, arg_sets, kwargs, limit))

    async def _gather_async(
        self,
        method_name: str,
        arg_sets: List[tuple[Any, ...]],
        kwargs: Dict[str, Any],
        limit: int,
    ) -> List[Any]:
        method = getattr(self._provider, method_name)
        semaphore = asyncio.Semaphore(limit)

        async def _one(index: int, args: tuple[Any, ...]) -> Any:
            async with semaphore:
                if self._cancelled.is_set():
                    raise asyncio.CancelledError()
                try:
                    if self.checkpoint is not None:
                        if index in self.checkpoint.texts:
                            return self.checkpoint.texts[index]
                        await self.checkpoint.before_request()
                    text = await method(*args, **kwargs)
                    if self.checkpoint is not None:
                        await self.checkpoint.record(index, text)
                    return text
                except BaseException:
                    # Set before the async-with releases the semaphore slot, so
                    # whichever queued chunk acquires next observes the flag.
                    self._cancelled.set()
                    raise

        tasks = [asyncio.create_task(_one(i, args)) for i, args in enumerate(arg_sets)]
        try:
            return list(await asyncio.gather(*tasks))
        except BaseException:
            self._cancelled.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    def cancel(self) -> None:
        """Cooperatively cancel queued work; in-flight requests still finish."""
        self._cancelled.set()

    def close(self) -> None:
        """Close the provider exactly once and shut its owning loop down."""
        if self._closed:
            return
        self._closed = True
        try:
            method = getattr(self._provider, "close", None)
            if method is None:
                return
            if inspect.iscoroutinefunction(method):
                if self._loop is not None and self._loop.is_running():
                    future = asyncio.run_coroutine_threadsafe(method(), self._loop)
                    future.result(timeout=30)
                else:
                    asyncio.run(method())
            else:
                method()
        except Exception:
            logger.debug("Не удалось закрыть ASR-провайдер", exc_info=True)
        finally:
            self._shutdown_loop()

    def _shutdown_loop(self) -> None:
        loop, thread = self._loop, self._loop_thread
        self._loop = self._loop_thread = None
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:
            pass
        if thread is not None:
            thread.join(timeout=10)
        if not loop.is_running() and not loop.is_closed():
            try:
                loop.close()
            except RuntimeError:
                pass


class GigaAMTranscriber:
    """
    Фасад транскрипции через LiteLLM ASR-шлюз.

    Класс сохраняет имя для обратной совместимости,
    но внутри использует облачный ASR вместо локальной GigaAM модели.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        asr_url: Optional[str] = None,
        asr_model: Optional[str] = None,
        hf_token: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        verbose: bool = False,
        proxy: Optional[str] = None,
        chunk_threshold: float = CHUNK_THRESHOLD_SEC,
        chunk_duration: float = CHUNK_DURATION_SEC,
        min_request_interval: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LITELLM_API_KEY", os.getenv("LLM_API_KEY", ""))
        self.asr_url = asr_url or os.getenv(
            "LITELLM_URL", "https://litellm.komolov.synology.me"
        )
        self.asr_model = asr_model or os.getenv("LITELLM_MODEL", "gigaamv3-generation")
        _ = proxy  # сохранён для совместимости подписи; прокси больше не используется
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self.diarization_socket = os.getenv("DIARIZATION_SOCKET", "").strip()
        self.cache_dir = (
            Path(cache_dir) if cache_dir else Path.home() / ".cache" / "gigaam_transcriber"
        )
        self.verbose = verbose
        self.chunk_threshold = chunk_threshold
        self.chunk_duration = chunk_duration
        self._min_request_interval = min_request_interval

        self._audio_processor: Optional[AudioProcessor] = None
        self._diarization_manager: Optional[DiarizationManager] = None
        self._cleaned = False

        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if verbose:
            logging.basicConfig(level=logging.DEBUG)

        logger.info(
            "GigaAMTranscriber инициализирован: asr_model=%s, asr_url=%s",
            self.asr_model,
            self.asr_url,
        )

    @property
    def audio_processor(self) -> AudioProcessor:
        """Процессор аудио (ленивая загрузка)."""
        if self._audio_processor is None:
            self._audio_processor = AudioProcessor()
        return self._audio_processor

    @property
    def diarization_manager(self) -> DiarizationManager:
        """Менеджер диаризации (ленивая загрузка)."""
        if self._diarization_manager is None:
            self._diarization_manager = DiarizationManager(
                hf_token=self.hf_token,
                device="auto",
            )
        return self._diarization_manager

    def __enter__(self) -> "GigaAMTranscriber":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Освобождение ресурсов (идемпотентно, допустим повторный вызов).

        ASR-провайдеры живут ровно одну операцию и закрываются их
        ``_ProviderSession``; временные чанки удаляются в finally каждого
        пути транскрипции. Здесь освобождаются лениво загруженные модели:
        менеджер диаризации (pyannote/GPU), процесс-широкий кэш моделей
        диаризации и аудио-процессор.
        """
        if getattr(self, "_cleaned", False):
            return
        self._cleaned = True
        released: List[str] = []
        if self._diarization_manager is not None:
            self._diarization_manager = None
            released.append("diarization_manager")
            self._release_cuda_memory()
        if release_diarization_models():
            released.append("diarization_model_cache")
        if self._audio_processor is not None:
            self._audio_processor = None
            released.append("audio_processor")
        logger.info(
            "Ресурсы освобождены: %s",
            ", ".join(released) if released else "нечего освобождать",
        )

    @staticmethod
    def _release_cuda_memory() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            logger.debug("Очистка CUDA-кэша пропущена", exc_info=True)

    def _validate_input(self, path: Path) -> None:
        """Валидация входного файла."""
        if not path.exists():
            raise FileNotFoundError(str(path))

        if path.stat().st_size == 0:
            raise EmptyFileError(str(path))

        if not self.audio_processor.is_supported_file(path):
            raise UnsupportedFormatError(path.suffix)

    def _prepare_audio(
        self, audio_path: Path, denoise: str = "none", *, needs_turns: bool = True
    ) -> tuple[Path, Optional[Path]]:
        temp_audio: Optional[Path] = None

        if audio_path.suffix.lower() != ".wav":
            temp_audio = self.audio_processor.normalize(audio_path, denoise=denoise)
            return temp_audio, temp_audio

        info = self.audio_processor.get_media_info(audio_path)
        convert = info.get("sample_rate") != 16000 or info.get("channels") != 1
        if self.diarization_socket and needs_turns and not convert:
            import wave

            # FFprobe reports the same codec for RIFF and RF64; check the worker's reader.
            convert = info.get("codec") != "pcm_s16le"
            if not convert:
                try:
                    with wave.open(str(audio_path), "rb"):
                        pass
                except (wave.Error, EOFError):
                    convert = True
        if convert:
            temp_audio = self.audio_processor.normalize(audio_path, denoise=denoise)
            return temp_audio, temp_audio

        return audio_path, None

    def _get_speaker_segments(
        self,
        audio_path: Path,
        mode: DiarizationMode,
        base_segments: Optional[List[TranscriptionSegment]] = None,
        **kwargs: Any,
    ) -> List[SpeakerSegment]:
        """Получить сегменты спикеров для выбранного режима диаризации."""
        if self.diarization_socket and mode in ("pyannote", "hybrid", "segments"):
            from .diarization_rpc import request_turns

            return request_turns(self.diarization_socket, audio_path, mode, base_segments, kwargs)

        if mode == "pyannote":
            return self.diarization_manager.diarize(audio_path, **kwargs)

        if mode == "hybrid":
            hybrid = HybridDiarization(hf_token=self.hf_token, device="auto")
            speech_segments = (
                [(s.start, s.end) for s in base_segments]
                if base_segments
                else hybrid_speech_segments(audio_path, self.audio_processor)
            )
            return hybrid.diarize(
                audio_path,
                speech_segments,
                num_speakers=kwargs.get("num_speakers"),
            )

        if mode == "segments":
            # Таймкоды фраз без спикеров: тот же сегментатор, что у hybrid
            # (VAD → запасной сплиттер пауз), но без эмбеддингов и кластеризации.
            return [
                SpeakerSegment(start=start, end=end, speaker=None)
                for start, end in hybrid_speech_segments(audio_path, self.audio_processor)
            ]

        raise DiarizationError(
            f"Неизвестный режим диаризации: {mode!r} "
            "(ожидается none/pyannote/hybrid/segments)"
        )

    def _job_turns(
        self, path: Path, requested: DiarizationMode, checkpoint: JobCheckpoint,
        options: dict[str, Any],
    ) -> list[SpeakerSegment]:
        """Only jobs can report a change of mode to the caller."""
        modes: list[DiarizationMode] = [requested]
        if requested == "pyannote":
            modes.append("hybrid")
        for mode in modes:
            checkpoint.stage("diarizing", 0.1)
            if mode == "pyannote" and not (self.hf_token or self.diarization_socket):
                logger.warning("pyannote: отсутствует HF_TOKEN, переход на Hybrid")
                continue
            try:
                turns = self._get_speaker_segments(path, mode=mode, **options)
            except (DiarizationError, RuntimeError, OSError, ValueError, ImportError) as exc:
                logger.warning("Разметка %s недоступна: %s", mode, type(exc).__name__)
                continue
            if turns:
                if mode != requested:
                    checkpoint.public.update(
                        effective_mode=mode,
                        warning="Расширенная диаризация недоступна. Использована простая (Hybrid).",
                    )
                return turns
            logger.warning("Разметка %s не нашла речи", mode)
        return []

    def transcribe(
        self,
        input_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        diarization: DiarizationMode = "none",
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        language: str = "ru",
        output_format: OutputFormat = "txt",
        merge_same_speaker: bool = True,
        min_segment_gap: float = 0.5,
        denoise: str = "none",
        provider_preference: Optional[str] = None,
        checkpoint: JobCheckpoint | None = None,
    ) -> TranscriptionResult:
        """Универсальный метод транскрипции аудио/видео."""
        input_path = Path(input_path)
        start_time = time.time()

        self._validate_input(input_path)
        if checkpoint is not None:
            checkpoint.restore()
        logger.info("Начало транскрипции: %s", input_path)

        # «segments» (таймкоды фраз без спикеров) HF_TOKEN не нужен: веса VAD
        # лежат в репозитории, эмбеддинги и кластеризация не запускаются.
        if (checkpoint is None and diarization in ("pyannote", "hybrid")
                and not (self.hf_token or self.diarization_socket)):
            warnings.warn(
                "HF_TOKEN не установлен, диаризация будет пропущена. "
                "Установите переменную окружения HF_TOKEN для диаризации."
            )
            diarization = "none"

        diarization_kwargs = {
            "num_speakers": num_speakers,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
        }

        provider = get_asr_provider(provider_preference)
        with _ProviderSession(provider, checkpoint) as session, _TRANSCRIPTION_LIMITER.slot():
            if self.audio_processor.is_video_file(input_path):
                result = self._transcribe_video(
                    input_path,
                    session=session,
                    diarization=diarization,
                    keep_temp_audio=False,
                    denoise=denoise,
                    language=language,
                    **diarization_kwargs,
                )
            else:
                result = self._transcribe_audio(
                    input_path,
                    session=session,
                    diarization=diarization,
                    denoise=denoise,
                    language=language,
                    **diarization_kwargs,
                )

        # «segments»: границы фраз задаёт сегментатор (пауза ≥
        # DIARIZATION_VAD_MIN_SILENCE_SECONDS, по умолчанию 0.5 с; запасной сплиттер
        # тишины — фиксированные 500 мс). У всех сегментов speaker=None, т.е.
        # «один спикер», и склейка соседних их стёрла бы.
        if merge_same_speaker and diarization != "segments" and result.segments:
            merger = SegmentMerger(MergeConfig(max_gap=min_segment_gap))
            result.segments = merger.merge_same_speaker_segments(
                result.segments,
                max_gap=min_segment_gap,
            )
            result.text = " ".join(seg.text for seg in result.segments)

        processing_time = time.time() - start_time
        result.processing_time = processing_time
        result.language = language
        result.model_name = self.asr_model
        result.metadata["source"] = str(input_path)
        result.metadata["asr_url"] = self.asr_url

        logger.info(
            "Транскрипция завершена за %.1fс (%d сегментов)",
            processing_time,
            len(result.segments),
        )

        if output_path:
            save_result(result, output_path, output_format)
            logger.info("Результат сохранён: %s", output_path)

        return result

    def _transcribe_audio(
        self,
        audio_path: Path,
        *,
        session: _ProviderSession,
        diarization: DiarizationMode = "none",
        denoise: str = "none",
        language: str = "ru",
        **diarization_kwargs: Any,
    ) -> TranscriptionResult:
        """Внутренний метод транскрипции аудио через ASR провайдер."""
        temp_audio: Optional[Path] = None
        try:
            checkpoint = session.checkpoint
            plan = checkpoint.plan if checkpoint is not None else None
            working_audio, temp_audio = self._prepare_audio(
                audio_path, denoise=denoise, needs_turns=plan is None and diarization != "none"
            )
            duration = self.audio_processor.get_duration(working_audio)

            def whole_file_segments() -> List[TranscriptionSegment]:
                """Сплошной текст одним сегментом на весь файл (режим «none»)."""
                text = self._transcribe_whole_file(
                    working_audio, duration, session=session,
                    denoise=denoise, language=language,
                )
                if not text:
                    raise EmptyAudioError(str(audio_path))
                return [TranscriptionSegment(text=text, start=0.0, end=duration)]

            segments: List[TranscriptionSegment]
            if plan is not None:
                diarization = plan["public"]["effective_mode"]
            elif checkpoint is not None:
                checkpoint.public["effective_mode"] = diarization
            synthetic_whole_file = diarization == "none"
            if synthetic_whole_file:
                segments = whole_file_segments()
            else:
                if plan is not None:
                    speaker_segments = [SpeakerSegment(**turn) for turn in plan["turns"]]
                elif checkpoint is not None:
                    speaker_segments = self._job_turns(working_audio, diarization, checkpoint, diarization_kwargs)
                else:
                    speaker_segments = self._get_speaker_segments(
                        working_audio, mode=diarization, **diarization_kwargs,
                    )
                segments = self._transcribe_segments(
                    working_audio,
                    session=session,
                    speaker_segments=speaker_segments,
                    keep_boundaries=diarization == "segments",
                    language=language,
                )
                if not segments:
                    if diarization != "segments" and checkpoint is None:
                        raise EmptyAudioError(str(audio_path))
                    # Сегментатор не нашёл речи (тихая запись) либо ASR не распознал
                    # ни одной вырезанной фразы: файл уходит в сплошную транскрипцию,
                    # а не в пустой результат. Текст будет, таймкодов фраз не будет.
                    logger.warning(
                        "Режим %s: %s в %s — файл транскрибируется целиком, без таймкодов фраз",
                        diarization,
                        "сегментатор не нашёл речи" if not speaker_segments
                        else "ASR вернул пустой текст для всех фраз",
                        working_audio.name,
                    )
                    if checkpoint is not None:
                        checkpoint.public.update(
                            effective_mode="none", speaker_count=0,
                            warning="Не удалось распознать речь по фразам. Текст без спикеров и таймкодов.",
                        )
                    segments = whole_file_segments()
                    synthetic_whole_file = True

            full_text = " ".join(seg.text for seg in segments)
            return TranscriptionResult(
                text=full_text,
                segments=segments,
                duration=duration,
                language=language,
                model_name=self.asr_model,
                processing_time=0,
                metadata={"source": str(audio_path), "synthetic_whole_file": synthetic_whole_file},
            )
        finally:
            if temp_audio and temp_audio != audio_path and temp_audio.exists():
                try:
                    temp_audio.unlink()
                except Exception:
                    pass

    def _transcribe_whole_file(
        self,
        working_audio: Path,
        duration: float,
        *,
        session: _ProviderSession,
        denoise: str,
        language: str,
    ) -> str:
        """Сплошной текст без меток времени: один запрос либо куски для длинного файла."""
        asr_kwargs: Dict[str, Any] = {
            "language": language,
            "diarization": False,
            "denoise": denoise not in ("none", "", None),
        }
        if session.checkpoint is not None:
            asr_kwargs["checkpoint"] = session.checkpoint
        if duration >= self.chunk_threshold:
            return self._transcribe_chunked(
                working_audio, duration, session=session, **asr_kwargs,
            )
        if session.checkpoint is not None:
            session.checkpoint.begin({"kind": "whole", "layout": [[0, duration]]}, 1)
            return session.gather("transcribe", [(str(working_audio),)], kwargs=asr_kwargs)[0].strip()
        return session.call(
            "transcribe", str(working_audio), **asr_kwargs,
        ).strip()

    def _transcribe_segments(
        self,
        working_audio: Path,
        *,
        session: _ProviderSession,
        speaker_segments: List[SpeakerSegment],
        keep_boundaries: bool,
        language: str,
    ) -> List[TranscriptionSegment]:
        """По одному запросу к ASR на каждый речевой сегмент; сегменты без текста отбрасываются.

        ``keep_boundaries=False`` (диаризация): соседние сегменты одного спикера
        склеиваются в реплики. ``keep_boundaries=True`` (режим «segments»):
        границы сегментатора сохраняются — они и есть таймкоды фраз; короткие
        (< 1 с) куски всё равно уходят соседям, чтобы ASR не галлюцинировал.
        """
        if not speaker_segments:
            # Пустой список не уходит провайдеру: ASR нечего распознавать.
            return []
        checkpoint = session.checkpoint
        turns = [{"start": float(s.start), "end": float(s.end), "speaker": s.speaker}
                 for s in speaker_segments] if checkpoint is not None else []
        merger = SegmentMerger(MergeConfig(min_presplit_duration=1.0))
        if not keep_boundaries:
            speaker_segments = merger.merge_speaker_segments(speaker_segments)
        speaker_segments = merger.merge_short_speaker_segments(speaker_segments)
        segment_dicts = [
            {"start": seg.start, "end": seg.end, "speaker": seg.speaker}
            for seg in speaker_segments
        ]
        segment_dicts, group_sizes = self._split_oversized_segments(
            segment_dicts, self.chunk_duration,
        )
        if checkpoint is not None:
            checkpoint.public["speaker_count"] = len({s.speaker for s in speaker_segments if s.speaker})
            checkpoint.begin({"kind": "segments", "turns": turns, "layout": segment_dicts}, len(segment_dicts))
        api_segments = session.call(
            "transcribe_segments", str(working_audio), segment_dicts,
            language=language,
            **({"checkpoint": checkpoint} if checkpoint is not None else {}),
        )
        return [
            seg
            for seg in self._recombine_subsegments(api_segments, speaker_segments, group_sizes)
            if seg.text and seg.text.strip()
        ]

    @staticmethod
    def _split_oversized_segments(
        segment_dicts: List[Dict[str, Any]],
        max_duration: float,
    ) -> tuple[List[Dict[str, Any]], List[int]]:
        """Нарезать сегменты длиннее ``max_duration`` на части того же спикера.

        Один запрос к ASR-провайдеру ограничен размером файла бэкенда
        (25 MiB ≈ 819 c WAV 16kHz-mono), поэтому монолог длиннее лимита
        делится на подряд идущие подсегменты. Возвращает ``(подсегменты,
        group_sizes)``, где ``group_sizes[i]`` — число подсегментов исходного
        сегмента ``i``; ``_recombine_subsegments`` склеивает их обратно.
        """
        if max_duration <= 0:
            return segment_dicts, [1] * len(segment_dicts)
        result: List[Dict[str, Any]] = []
        group_sizes: List[int] = []
        for seg in segment_dicts:
            start = float(seg["start"])
            end = float(seg["end"])
            duration = end - start
            if duration <= max_duration:
                result.append(seg)
                group_sizes.append(1)
                continue
            parts = math.ceil(duration / max_duration)
            step = duration / parts
            for i in range(parts):
                result.append(
                    {
                        "start": start + i * step,
                        "end": min(start + (i + 1) * step, end),
                        "speaker": seg.get("speaker"),
                    }
                )
            group_sizes.append(parts)
        return result, group_sizes

    @staticmethod
    def _recombine_subsegments(
        api_segments: List[TranscriptionSegment],
        speaker_segments: List[Any],
        group_sizes: List[int],
    ) -> List[TranscriptionSegment]:
        """Склеить тексты подсегментов обратно в исходные сегменты спикеров."""
        result: List[TranscriptionSegment] = []
        idx = 0
        for seg, count in zip(speaker_segments, group_sizes):
            pieces = api_segments[idx:idx + count]
            idx += count
            text = " ".join(
                piece.text.strip() for piece in pieces if piece.text and piece.text.strip()
            )
            result.append(
                TranscriptionSegment(
                    text=text,
                    start=seg.start,
                    end=seg.end,
                    speaker=seg.speaker,
                )
            )
        return result

    def _transcribe_chunked(
        self,
        audio_path: Path,
        duration: float,
        *,
        session: _ProviderSession,
        **asr_kwargs: Any,
    ) -> str:
        _ = duration
        chunks = self.audio_processor.split_audio(
            audio_path,
            chunk_duration=self.chunk_duration,
        )
        chunk_files = [chunk[0] for chunk in chunks]
        try:
            if session.checkpoint is not None:
                layout = [[start, length] for _, start, length in chunks]
                session.checkpoint.begin({"kind": "whole", "layout": layout}, len(chunks))
            texts = session.gather(
                "transcribe",
                [(str(path),) for path in chunk_files],
                kwargs=asr_kwargs,
            )
            cleaned = [text.strip() if text else "" for text in texts]
            return " ".join(text for text in cleaned if text)
        finally:
            for chunk_file in chunk_files:
                try:
                    chunk_file.unlink()
                except Exception:
                    pass
            if chunk_files:
                shutil.rmtree(chunk_files[0].parent, ignore_errors=True)

    def _transcribe_video(
        self,
        video_path: Path,
        *,
        session: _ProviderSession,
        keep_temp_audio: bool = False,
        **kwargs: Any,
    ) -> TranscriptionResult:
        temp_audio: Optional[Path] = None
        denoise = kwargs.pop("denoise", "none")
        try:
            logger.info("Извлечение аудио из видео: %s", video_path)
            temp_audio = self.audio_processor.extract_audio_from_video(
                video_path,
                normalize=True,
            )

            result = self._transcribe_audio(temp_audio, session=session, denoise=denoise, **kwargs)
            result.metadata["source"] = str(video_path)
            result.metadata["source_type"] = "video"
            return result
        finally:
            if not keep_temp_audio and temp_audio and temp_audio.exists():
                try:
                    temp_audio.unlink()
                except Exception:
                    pass

    def _apply_diarization(
        self,
        audio_path: Path,
        segments: List[TranscriptionSegment],
        mode: DiarizationMode,
        **kwargs: Any,
    ) -> List[TranscriptionSegment]:
        """Совместимый метод: пере-сопоставление спикеров по готовым сегментам."""
        if mode == "none" or not segments:
            return segments

        speaker_segments = self._get_speaker_segments(
            audio_path,
            mode=mode,
            base_segments=segments,
            **kwargs,
        )
        if not speaker_segments:
            return segments

        return self.diarization_manager.map_speakers_to_transcription(
            segments,
            speaker_segments,
        )

    def audio2text(
        self,
        in_audio: Union[str, Path],
        out_text: Optional[Union[str, Path]] = None,
        diarization: DiarizationMode = "none",
        **kwargs: Any,
    ) -> TranscriptionResult:
        """Транскрибация аудио файла."""
        return self.transcribe(
            in_audio,
            output_path=out_text,
            diarization=diarization,
            **kwargs,
        )

    def video2text(
        self,
        in_video: Union[str, Path],
        out_text: Optional[Union[str, Path]] = None,
        diarization: DiarizationMode = "none",
        keep_temp_audio: bool = False,
        **kwargs: Any,
    ) -> TranscriptionResult:
        """Транскрибация видео файла."""
        _ = keep_temp_audio  # Для совместимости сигнатуры
        return self.transcribe(
            in_video,
            output_path=out_text,
            diarization=diarization,
            **kwargs,
        )

    def transcribe_batch(
        self,
        input_paths: List[Union[str, Path]],
        output_dir: Optional[Union[str, Path]] = None,
        diarization: DiarizationMode = "none",
        n_workers: int = 1,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        **kwargs: Any,
    ) -> List[TranscriptionResult]:
        """Пакетная обработка нескольких файлов (с поддержкой потоков)."""
        total = len(input_paths)
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        ordered_paths = [Path(p) for p in input_paths]
        results: List[Optional[TranscriptionResult]] = [None] * total

        def _process_one(idx: int, input_path: Path) -> tuple[int, TranscriptionResult]:
            output_path = output_dir / f"{input_path.stem}.txt" if output_dir else None
            try:
                result = self.transcribe(
                    input_path,
                    output_path=output_path,
                    diarization=diarization,
                    **kwargs,
                )
                return idx, result
            except Exception as e:
                logger.error("Ошибка при обработке %s: %s", input_path, e)
                return idx, TranscriptionResult(
                    text="",
                    segments=[],
                    duration=0,
                    language="ru",
                    model_name=self.asr_model,
                    processing_time=0,
                    metadata={"source": str(input_path), "error": str(e)},
                )

        if n_workers <= 1:
            for i, input_path in enumerate(ordered_paths):
                if progress_callback:
                    progress_callback(i, total, input_path.name)
                idx, result = _process_one(i, input_path)
                results[idx] = result
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = {
                    executor.submit(_process_one, i, input_path): i
                    for i, input_path in enumerate(ordered_paths)
                }
                done_count = 0
                for future in as_completed(futures):
                    idx, result = future.result()
                    results[idx] = result
                    done_count += 1
                    if progress_callback:
                        progress_callback(done_count, total, ordered_paths[idx].name)

        if progress_callback:
            progress_callback(total, total, "Готово")

        return [r for r in results if r is not None]

    def get_model_info(self) -> Dict[str, Any]:
        """Получить информацию о текущей ASR конфигурации."""
        return {
            "model_name": self.asr_model,
            "asr_url": self.asr_url,
            "provider": "per-request (via factory)",
            "hf_token_set": self.hf_token is not None,
            "api_key_set": bool(self.api_key),
            "cache_dir": str(self.cache_dir),
        }


def create_transcriber(
    api_key: Optional[str] = None,
    asr_url: Optional[str] = None,
    asr_model: Optional[str] = None,
    hf_token: Optional[str] = None,
    **kwargs: Any,
) -> GigaAMTranscriber:
    """Фабричная функция создания GigaAMTranscriber (на LiteLLM ASR)."""
    return GigaAMTranscriber(
        api_key=api_key,
        asr_url=asr_url,
        asr_model=asr_model,
        hf_token=hf_token,
        **kwargs,
    )
