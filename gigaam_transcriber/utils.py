import hashlib
import logging
import os
import re
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def format_time(seconds: float, style: str = "auto") -> str:
    """Форматирует время в секундах; cc — сотые, mmm — миллисекунды.

    - "auto": MM:SS:cc, с часа — HH:MM:SS:cc
    - "full": всегда HH:MM:SS:cc
    - "short": MM:SS, с часа — H:MM:SS без ведущего нуля у часов
    - "srt": HH:MM:SS,mmm
    - "vtt": HH:MM:SS.mmm
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    full_secs = int(secs)

    if style == "srt":
        millis = int((secs - full_secs) * 1000)
        return f"{hours:02d}:{minutes:02d}:{full_secs:02d},{millis:03d}"

    elif style == "vtt":
        millis = int((secs - full_secs) * 1000)
        return f"{hours:02d}:{minutes:02d}:{full_secs:02d}.{millis:03d}"

    elif style == "short":
        if hours > 0:
            return f"{hours}:{minutes:02d}:{full_secs:02d}"
        return f"{minutes:02d}:{full_secs:02d}"

    elif style == "full":
        centis = int((secs - full_secs) * 100)
        return f"{hours:02d}:{minutes:02d}:{full_secs:02d}:{centis:02d}"

    else:  # auto
        centis = int((secs - full_secs) * 100)
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{full_secs:02d}:{centis:02d}"
        return f"{minutes:02d}:{full_secs:02d}:{centis:02d}"


def parse_time(time_str: str) -> float:
    """Возвращает время в секундах.

    Форматы: HH:MM:SS, HH:MM:SS.mmm, HH:MM:SS,mmm, HH:MM:SS:cc,
    MM:SS, MM:SS.mmm, SS и SS.mmm. Для двух частей SS:cc
    (секунды и сотые) выбирается только при первой части < 60
    и второй >= 60; иначе используется MM:SS.
    """
    time_str = time_str.replace(",", ".").replace(":", " ").strip()
    parts = time_str.split()

    if len(parts) == 1:
        return float(parts[0])

    elif len(parts) == 2:
        minutes_or_secs = float(parts[0])
        secs_or_centis = float(parts[1])

        if minutes_or_secs >= 60:
            return minutes_or_secs * 60 + secs_or_centis
        elif secs_or_centis >= 60:
            return minutes_or_secs + secs_or_centis / 100
        else:
            return minutes_or_secs * 60 + secs_or_centis

    elif len(parts) == 3:
        hours = float(parts[0])
        minutes = float(parts[1])
        secs = float(parts[2])
        return hours * 3600 + minutes * 60 + secs

    elif len(parts) == 4:
        hours = float(parts[0])
        minutes = float(parts[1])
        secs = float(parts[2])
        centis = float(parts[3])
        return hours * 3600 + minutes * 60 + secs + centis / 100

    raise ValueError(f"Неверный формат времени: {time_str}")


def get_file_hash(file_path: Path, algorithm: str = "md5") -> str:
    """Возвращает хэш файла в шестнадцатеричном виде."""
    hasher = hashlib.new(algorithm)

    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)

    return hasher.hexdigest()


def sanitize_filename(filename: str) -> str:
    """Очищает имя файла, сохраняя расширение при усечении."""
    filename = re.sub(r'[<>:"/\\|?*]', '_', filename)
    filename = filename.strip('. ')
    if len(filename) > 200:
        name, ext = os.path.splitext(filename)
        filename = name[:200 - len(ext)] + ext

    return filename or "unnamed"


def ensure_dir(path: Path | str) -> Path:
    """Создаёт недостающие каталоги, включая родительские."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_output_path(
    input_path: Path | str,
    output_dir: Optional[Path | str] = None,
    suffix: str = "",
    extension: str = ".txt",
) -> Path:
    """Строит выходной путь на основе имени входного файла.

    Если задан output_dir, создаёт его; иначе использует каталог input_path.
    """
    input_path = Path(input_path)

    stem = input_path.stem
    if suffix:
        stem = f"{stem}{suffix}"

    if output_dir:
        output_dir = Path(output_dir)
        ensure_dir(output_dir)
    else:
        output_dir = input_path.parent

    output_path = output_dir / f"{stem}{extension}"

    return output_path


def format_duration_human(seconds: float) -> str:
    """Форматирует длительность в секундах без дробной части.

    Примеры: 45.3 → "45 сек", 125.7 → "2 мин 5 сек",
    3725.2 → "1 ч 2 мин 5 сек".
    """
    if seconds < 60:
        return f"{int(seconds)} сек"

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    parts = []
    if hours > 0:
        parts.append(f"{hours} ч")
    if minutes > 0:
        parts.append(f"{minutes} мин")
    if secs > 0 or not parts:
        parts.append(f"{secs} сек")

    return " ".join(parts)


_LLM_LOGGER_NAME = "gigaam_transcriber.llm"
_LLM_HANDLER_LOCK = threading.Lock()


def _attach_llm_file_handler(llm_log_path: Path) -> bool:
    """Attach the rotating LLM file handler; idempotent per target file.

    Concurrent callers for the same path end up with exactly one handler
    (losers close their duplicate); raises PermissionError/OSError when the
    path is not writable so setup_logging can fall back to stderr.
    """
    handler = RotatingFileHandler(
        str(llm_log_path),
        maxBytes=50 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    ))
    llm_logger = logging.getLogger(_LLM_LOGGER_NAME)
    with _LLM_HANDLER_LOCK:
        for existing in llm_logger.handlers:
            if getattr(existing, "baseFilename", None) == handler.baseFilename:
                handler.close()
                return True
        llm_logger.addHandler(handler)
        llm_logger.setLevel(logging.INFO)
    return True


def setup_logging(
    level: int = logging.INFO,
    format_str: Optional[str] = None,
    log_file: Optional[Path | str] = None,
) -> None:
    """Настраивает вывод в stderr и, при наличии log_file, в файл.

    Ротация LLM-лога использует log_file, иначе LLM_LOG_FILE или путь
    по умолчанию. Пустая LLM_LOG_FILE отключает файловый LLM-лог,
    если log_file не задан.
    """
    if format_str is None:
        format_str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler()]

    if log_file:
        log_file = Path(log_file)
        ensure_dir(log_file.parent)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=format_str,
        handlers=handlers,
    )

    llm_log_file = log_file or os.getenv("LLM_LOG_FILE", "/var/log/dialogscribe/llm.log")
    if llm_log_file:
        try:
            llm_log_path = Path(llm_log_file)
            ensure_dir(llm_log_path.parent)
            _attach_llm_file_handler(llm_log_path)
        except (PermissionError, OSError):
            logging.getLogger(_LLM_LOGGER_NAME).warning(
                "Cannot create LLM log file %s — falling back to stderr only",
                llm_log_file,
            )


class ProgressTracker:
    """Считает шаги и пишет в лог ход выполнения."""

    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description

    def update(self, n: int = 1) -> None:
        self.current += n
        logger.info(f"{self.description}: {self.current}/{self.total}")

    def set(self, n: int) -> None:
        self.current = n
        logger.info(f"{self.description}: {self.current}/{self.total}")

    @property
    def progress(self) -> float:
        """Прогресс в процентах."""
        if self.total == 0:
            return 0
        return (self.current / self.total) * 100

    @property
    def is_complete(self) -> bool:
        return self.current >= self.total
