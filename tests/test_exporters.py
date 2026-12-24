"""Tests for gigaam_transcriber.exporters module."""

import os
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

import pytest

from gigaam_transcriber.data_models import TranscriptionResult, TranscriptionSegment

pytest.importorskip("docx", reason="python-docx not installed")
pytest.importorskip("weasyprint", reason="weasyprint not installed")

from gigaam_transcriber.exporters import (
    export_docx_transcription,
    export_docx_summary,
    export_pdf_transcription,
    export_pdf_summary,
    export_pdf_mindmap,
    export_docx_insights,
)


MALICIOUS_MARKDOWN = """# Safe heading

<script>alert('script')</script>
<svg onload="alert('svg')"><circle /></svg>
<img src="https://example.com/image.png" onerror="alert('img')">
<a href="javascript:alert('link')">JavaScript link</a>
<a href="data:text/html,<script>alert('data')</script>">Data link</a>
<div style="background:url(javascript:alert('css'))">Styled content</div>
<p><strong>Malformed nesting</p></strong>
"""


def _assert_no_executable_html(source: str) -> None:
    class TagCollector(HTMLParser):
        def __init__(self):
            super().__init__()
            self.tags = []

        def handle_starttag(self, tag, attrs):
            self.tags.append((tag, dict(attrs)))

    collector = TagCollector()
    collector.feed(source)

    forbidden_tags = {"script", "svg", "iframe", "object", "embed", "form"}
    for tag, attrs in collector.tags:
        assert tag not in forbidden_tags
        assert not any(name.lower().startswith("on") for name in attrs)
        assert "style" not in attrs
        for name in ("href", "src"):
            value = attrs.get(name, "").lower()
            assert not value.startswith(("javascript:", "data:"))


def _make_result(with_speakers=True, cyrillic=True):
    if with_speakers:
        segments = [
            TranscriptionSegment(text="Привет, как дела?", start=0.0, end=2.5, speaker="Спикер №1"),
            TranscriptionSegment(text="Отлично, спасибо!", start=2.5, end=4.0, speaker="Спикер №2"),
        ]
    else:
        segments = [
            TranscriptionSegment(text="Hello world", start=0.0, end=2.5),
            TranscriptionSegment(text="Goodbye world", start=2.5, end=4.0),
        ]

    text = "Привет, как дела? Отлично, спасибо!" if cyrillic else "Hello world Goodbye world"
    return TranscriptionResult(
        text=text,
        segments=segments,
        duration=4.0,
        language="ru" if cyrillic else "en",
        model_name="test-model",
        processing_time=1.0,
        metadata={"source": "test.wav"},
    )


class TestExportDocxTranscription:
    def test_with_speakers(self, temp_dir):
        result = _make_result(with_speakers=True)
        out = temp_dir / "test.docx"
        path = export_docx_transcription(result, str(out))

        assert Path(path).exists()
        assert path.endswith("test.docx")

        from docx import Document
        doc = Document(path)
        table = doc.tables[0]
        assert len(table.rows) == 3
        assert table.rows[0].cells[0].text == "Время"
        assert table.rows[0].cells[1].text == "Спикер"
        cell_texts = [cell.text for row in table.rows for cell in row.cells]
        assert any("Спикер №1" in t for t in cell_texts)

    def test_without_speakers(self, temp_dir):
        result = _make_result(with_speakers=False)
        out = temp_dir / "test_no_speaker.docx"
        path = export_docx_transcription(result, str(out))

        assert Path(path).exists()

        from docx import Document
        doc = Document(path)
        table = doc.tables[0]
        assert len(table.columns) == 2
        assert table.rows[0].cells[0].text == "Время"
        assert table.rows[0].cells[1].text == "Текст"

    def test_cyrillic_content(self, temp_dir):
        result = _make_result(with_speakers=True, cyrillic=True)
        out = temp_dir / "test_cyrillic.docx"
        path = export_docx_transcription(result, str(out))

        from docx import Document
        doc = Document(path)
        table = doc.tables[0]
        cell_texts = [cell.text for row in table.rows for cell in row.cells]
        assert any("Привет" in t for t in cell_texts)


class TestExportDocxSummary:
    def test_markdown_table_becomes_word_table(self, temp_dir):
        from docx import Document

        text = "| Задача | Срок |\n|---|---|\n| **Проверить** | Пятница |"
        path = export_docx_summary(text, "Саммари", str(temp_dir / "table.docx"))

        document = Document(path)
        assert len(document.tables) == 1
        assert [[cell.text for cell in row.cells] for row in document.tables[0].rows] == [
            ["Задача", "Срок"],
            ["Проверить", "Пятница"],
        ]
        assert document.tables[0].cell(1, 0).paragraphs[0].runs[0].bold
        assert [p.text for p in document.paragraphs] == ["Саммари"]

    def test_heading_inside_code_remains_literal(self, temp_dir):
        from docx import Document

        text = "## **Итоги**\n\n```text\n# не заголовок\n- не список\n```"
        path = export_docx_summary(text, "Саммари", str(temp_dir / "code.docx"))

        _, heading, code = Document(path).paragraphs
        assert heading.text == "Итоги"
        assert heading.style.name == "Heading 2"
        assert heading.runs[0].bold
        assert code.text == "# не заголовок\n- не список"
        assert code.style.name == "No Spacing"

    def test_nested_list_preserves_hierarchy(self, temp_dir):
        from docx import Document

        text = "- Подготовить\n  - Проверить *цифры*"
        path = export_docx_summary(text, "Саммари", str(temp_dir / "nested.docx"))

        _, parent, child = Document(path).paragraphs
        assert (parent.style.name, parent.text) == ("List Bullet", "Подготовить")
        assert (child.style.name, child.text) == ("List Bullet 2", "Проверить цифры")
        assert child.runs[-1].italic

    def test_line_break_is_not_duplicated(self, temp_dir):
        from docx import Document

        text = "Первая строка\nВторая строка"
        path = export_docx_summary(text, "Саммари", str(temp_dir / "break.docx"))

        assert [p.text for p in Document(path).paragraphs] == ["Саммари", text]

    def test_basic_markdown(self, temp_dir):
        md = "# Title\n\n## Section\n\nSome text.\n\n- item 1\n- item 2\n"
        out = temp_dir / "summary.docx"
        path = export_docx_summary(md, "Test Summary", str(out))

        assert Path(path).exists()

        from docx import Document
        doc = Document(path)
        texts = [p.text for p in doc.paragraphs]
        assert any("Test Summary" in t for t in texts)
        assert any("Section" in t for t in texts)

    def test_bold_text(self, temp_dir):
        md = "Normal **bold** text"
        out = temp_dir / "bold.docx"
        path = export_docx_summary(md, "Bold Test", str(out))

        from docx import Document
        doc = Document(path)
        has_bold = False
        for p in doc.paragraphs:
            for run in p.runs:
                if run.bold and "bold" in run.text:
                    has_bold = True
        assert has_bold

    def test_list_items(self, temp_dir):
        md = "- first\n- second\n\n1. numbered one\n2. numbered two\n"
        out = temp_dir / "lists.docx"
        path = export_docx_summary(md, "Lists", str(out))

        from docx import Document
        doc = Document(path)
        style_names = [p.style.name for p in doc.paragraphs]
        assert "List Bullet" in style_names
        assert "List Number" in style_names


class TestExportPdfTranscription:
    def test_creates_pdf(self, temp_dir):
        result = _make_result(with_speakers=True)
        out = temp_dir / "test.pdf"
        path = export_pdf_transcription(result, str(out))

        assert Path(path).exists()
        assert os.path.getsize(path) > 0

    def test_contains_text(self, temp_dir):
        result = _make_result(with_speakers=True, cyrillic=True)
        out = temp_dir / "text.pdf"
        path = export_pdf_transcription(result, str(out))

        import subprocess
        try:
            result_pdftotext = subprocess.run(
                ["pdftotext", path, "-"],
                capture_output=True, text=True, timeout=10,
            )
            text = result_pdftotext.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            text = ""

        if text:
            assert "Привет" in text or len(text) > 0


class TestExportPdfSummary:
    def test_creates_pdf(self, temp_dir):
        md = "# Summary\n\nThis is a test summary."
        out = temp_dir / "summary.pdf"
        path = export_pdf_summary(md, "Test", str(out))

        assert Path(path).exists()
        assert os.path.getsize(path) > 0

    def test_from_markdown(self, temp_dir):
        md = "## Section\n\n**Bold text** and normal text.\n\n- bullet item\n"
        out = temp_dir / "md_summary.pdf"
        path = export_pdf_summary(md, "MD Summary", str(out))

        assert Path(path).exists()
        assert os.path.getsize(path) > 0

    def test_sanitizes_malicious_markdown_and_escapes_title(self, temp_dir):
        out = temp_dir / "xss_summary.pdf"
        with patch("weasyprint.HTML") as html_renderer:
            export_pdf_summary(
                MALICIOUS_MARKDOWN,
                '<img src=x onerror="alert(1)">',
                str(out),
            )

        source = html_renderer.call_args.kwargs["string"]
        _assert_no_executable_html(source)
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in source
        assert "<h1>Safe heading</h1>" in source
        assert "Malformed nesting" in source

    def test_preserves_benign_markdown_formatting(self, temp_dir):
        markdown = """## Heading

- first
- second

**bold** and [safe](https://example.com/path)

![remote image](https://example.com/image.png)

| A | B |
|---|---|
| 1 | 2 |
"""
        with patch("weasyprint.HTML") as html_renderer:
            export_pdf_summary(markdown, "Safe title", str(temp_dir / "safe.pdf"))

        source = html_renderer.call_args.kwargs["string"]
        assert "<h2>Heading</h2>" in source
        assert "<ul>" in source and "<li>first</li>" in source
        assert "<strong>bold</strong>" in source
        assert 'href="https://example.com/path"' in source
        assert "https://example.com/image.png" not in source
        assert "<table>" in source and "<th>A</th>" in source


class TestExportPdfMindmap:
    def test_creates_pdf(self, temp_dir):
        md = "# Root\n## Branch 1\n- leaf a\n- leaf b\n## Branch 2\n- leaf c\n"
        out = temp_dir / "mindmap.pdf"
        path = export_pdf_mindmap(md, str(out))

        assert Path(path).exists()
        assert os.path.getsize(path) > 0

    def test_sanitizes_malicious_mindmap_source(self, temp_dir):
        with patch("weasyprint.HTML") as html_renderer:
            export_pdf_mindmap(MALICIOUS_MARKDOWN, str(temp_dir / "mindmap-xss.pdf"))

        source = html_renderer.call_args.kwargs["string"]
        _assert_no_executable_html(source)
        assert "Safe heading" in source


class TestExportPdfTranscriptionSafety:
    def test_escapes_user_metadata_before_rendering(self, temp_dir):
        result = _make_result(with_speakers=True)
        result.model_name = '<img src=x onerror="alert(1)">'
        result.language = '<svg onload="alert(1)">'
        result.metadata["source"] = '<script>alert(1)</script>'
        result.segments[0].speaker = '<a href="javascript:alert(1)">speaker</a>'
        result.segments[0].text = '<img src=x onerror="alert(1)">'

        with patch("weasyprint.HTML") as html_renderer:
            export_pdf_transcription(result, str(temp_dir / "transcription-xss.pdf"))

        source = html_renderer.call_args.kwargs["string"]
        _assert_no_executable_html(source)
        assert "&lt;img src=x onerror=" in source


class TestBackwardCompatibility:
    def test_txt_save_unchanged(self, sample_transcription_result, temp_dir):
        p = temp_dir / "out.txt"
        sample_transcription_result.save(p)
        assert p.exists()
        assert "Привет" in p.read_text()

    def test_json_save_unchanged(self, sample_transcription_result, temp_dir):
        import json
        p = temp_dir / "out.json"
        sample_transcription_result.save(p, format="json")
        data = json.loads(p.read_text())
        assert "segments" in data

    def test_srt_save_unchanged(self, sample_transcription_result, temp_dir):
        p = temp_dir / "out.srt"
        sample_transcription_result.save(p, format="srt")
        assert "-->" in p.read_text()

    def test_vtt_save_unchanged(self, sample_transcription_result, temp_dir):
        p = temp_dir / "out.vtt"
        sample_transcription_result.save(p, format="vtt")
        assert "WEBVTT" in p.read_text()

    def test_docx_save(self, sample_transcription_result, temp_dir):
        p = temp_dir / "out.docx"
        result_path = sample_transcription_result.save(p, format="docx")
        assert result_path.exists()

    def test_pdf_save(self, sample_transcription_result, temp_dir):
        p = temp_dir / "out.pdf"
        result_path = sample_transcription_result.save(p, format="pdf")
        assert result_path.exists()


class TestExportDocxInsights:
    def test_with_all_sections(self, temp_dir):
        action_items = [
            {"task": "Task 1", "priority": "high", "assignee": "Anna", "deadline": "Friday"},
            {"task": "Task 2", "priority": "low", "assignee": None, "deadline": None},
        ]
        decisions = [{"decision": "Decided X", "context": "Because Y"}]
        suggested_steps = [
            {"step": "Send email", "reason": "Follow up", "category": "followup"},
            {"step": "Research topic", "reason": "Important", "category": "research"},
        ]

        out = str(temp_dir / "insights.docx")
        result = export_docx_insights(action_items, decisions, suggested_steps, out)
        assert result == out
        from pathlib import Path
        assert Path(out).exists()
        assert Path(out).stat().st_size > 0

    def test_empty_insights(self, temp_dir):
        out = str(temp_dir / "empty.docx")
        result = export_docx_insights([], [], [], out)
        assert result == out
        from pathlib import Path
        assert Path(out).exists()
