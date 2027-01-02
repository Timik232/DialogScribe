"""Форматы вывода транскрипции GigaAM."""

from pathlib import Path
from typing import List, Optional

from .data_models import (
    OutputFormat,
    TranscriptionResult,
    TranscriptionSegment,
    _format_time_txt,
)


class OutputFormatter:
    """Форматтер для вывода результатов транскрипции."""

    def __init__(
        self,
        include_timestamps: bool = True,
        include_speakers: bool = True,
        speaker_format: str = "{speaker}:",
        timestamp_format: str = "[{start} - {end}]",
    ):
        self.include_timestamps = include_timestamps
        self.include_speakers = include_speakers
        self.speaker_format = speaker_format
        self.timestamp_format = timestamp_format

    def format(
        self,
        result: TranscriptionResult,
        output_format: OutputFormat = "txt",
    ) -> str:
        """Форматирует результат; для неизвестного формата вызывает ValueError."""
        formatters = {
            "txt": self._format_txt,
            "json": self._format_json,
            "srt": self._format_srt,
            "vtt": self._format_vtt,
        }

        formatter = formatters.get(output_format)
        if formatter is None:
            raise ValueError(f"Неизвестный формат: {output_format}")

        return formatter(result)

    def _format_txt(self, result: TranscriptionResult) -> str:
        return result.to_txt(
            include_timestamps=self.include_timestamps,
            include_speakers=self.include_speakers,
        )

    def _format_json(self, result: TranscriptionResult) -> str:
        return result.to_json()

    def _format_srt(self, result: TranscriptionResult) -> str:
        return result.to_srt()

    def _format_vtt(self, result: TranscriptionResult) -> str:
        return result.to_vtt()


class TranscriptFormatter:
    """Представляет транскрипцию как диалог, сценарий, Markdown или таблицу."""

    @staticmethod
    def format_dialogue(
        segments: List[TranscriptionSegment],
        line_width: int = 80,
        show_timestamps: bool = True,
    ) -> str:
        """Выводит реплики без переноса строк; line_width задаёт ширину рамки."""
        lines = ["═" * line_width]

        for seg in segments:
            if show_timestamps:
                start_str = _format_time_txt(seg.start)
                end_str = _format_time_txt(seg.end)
                lines.append(f"[{start_str} - {end_str}]")

            if seg.speaker:
                lines.append(f"{seg.speaker}: {seg.text}")
            else:
                lines.append(seg.text)

            lines.append("")

        lines.append("═" * line_width)
        return "\n".join(lines)

    @staticmethod
    def format_screenplay(
        segments: List[TranscriptionSegment],
        uppercase_speakers: bool = True,
    ) -> str:
        """Выводит имя с отступом над репликой; если имени нет, пишет «ГОВОРЯЩИЙ»."""
        lines = []

        for seg in segments:
            speaker = seg.speaker or "ГОВОРЯЩИЙ"
            if uppercase_speakers:
                speaker = speaker.upper()

            lines.append(f"                    {speaker}")
            lines.append(seg.text)
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def format_markdown(
        result: TranscriptionResult,
        include_metadata: bool = True,
    ) -> str:
        """Выводит реплики как цитаты Markdown с временными метками."""
        lines = ["# Транскрипция", ""]

        if include_metadata:
            source = result.metadata.get("source", "неизвестно")
            duration_str = _format_time_txt(result.duration)

            lines.extend([
                f"**Источник:** {source}  ",
                f"**Длительность:** {duration_str}  ",
                f"**Модель:** {result.model_name}  ",
                f"**Время обработки:** {result.processing_time:.1f}с  ",
                "",
                "## Текст",
                "",
            ])

        for seg in result.segments:
            start_str = _format_time_txt(seg.start)
            end_str = _format_time_txt(seg.end)

            if seg.speaker:
                lines.append(f"> **{seg.speaker}** ({start_str} - {end_str}):  ")
            else:
                lines.append(f"> ({start_str} - {end_str}):  ")

            lines.append(f"> {seg.text}")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def format_table(
        segments: List[TranscriptionSegment],
        delimiter: str = "|",
    ) -> str:
        """В тексте реплик заменяет разделители и переводы строк пробелами."""
        lines = [f"Start{delimiter}End{delimiter}Speaker{delimiter}Text"]

        for seg in segments:
            start_str = _format_time_txt(seg.start)
            end_str = _format_time_txt(seg.end)
            speaker = seg.speaker or ""
            text = seg.text.replace(delimiter, " ").replace("\n", " ")

            lines.append(f"{start_str}{delimiter}{end_str}{delimiter}{speaker}{delimiter}{text}")

        return "\n".join(lines)


def format_output(
    result: TranscriptionResult,
    output_format: OutputFormat = "txt",
    **kwargs
) -> str:
    """Форматирует транскрипцию, передавая kwargs в OutputFormatter."""
    formatter = OutputFormatter(**kwargs)
    return formatter.format(result, output_format)


def save_result(
    result: TranscriptionResult,
    path: Path | str,
    output_format: Optional[OutputFormat] = None,
) -> Path:
    """Сохраняет результат; без явного формата использует расширение или TXT."""
    path = Path(path)

    if output_format is None:
        ext_map = {
            ".txt": "txt",
            ".json": "json",
            ".srt": "srt",
            ".vtt": "vtt",
        }
        output_format = ext_map.get(path.suffix.lower(), "txt")

    return result.save(path, output_format)
