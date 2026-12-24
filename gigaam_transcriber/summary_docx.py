"""Render sanitized summary HTML into native Word blocks."""

from docx.document import Document
from docx.text.paragraph import Paragraph
from lxml.html import HtmlElement, fragment_fromstring


def _write_inline(
    paragraph: Paragraph, element: HtmlElement, *, bold: bool = False, italic: bool = False
) -> None:
    bold = bold or element.tag in {"b", "strong", "th"}
    italic = italic or element.tag in {"em", "i"}

    def write(text: str | None) -> None:
        if not text:
            return
        # A newline in inline HTML is whitespace; only <br> adds a Word line break.
        text = text.strip("\n").replace("\n", " ")
        if not text:
            return
        run = paragraph.add_run(text)
        if bold:
            run.bold = True
        if italic:
            run.italic = True

    write(element.text)
    for child in element:
        if child.tag == "br":
            paragraph.add_run().add_break()
        elif child.tag not in {"ul", "ol"}:
            _write_inline(paragraph, child, bold=bold, italic=italic)
        write(child.tail)


def _write_list(document: Document, element: HtmlElement, depth: int = 1) -> None:
    style = "List Number" if element.tag == "ol" else "List Bullet"
    if depth > 1:
        style = f"{style} {min(depth, 3)}"
    for item in element.findall("li"):
        _write_inline(document.add_paragraph(style=style), item)
        for child in item:
            if child.tag in {"ul", "ol"}:
                _write_list(document, child, depth + 1)


def _write_table(document: Document, element: HtmlElement) -> None:
    rows = [list(row) for row in element.xpath("./thead/tr | ./tbody/tr | ./tr")]
    columns = max((len(row) for row in rows), default=0)
    if not columns:
        return
    table = document.add_table(rows=len(rows), cols=columns, style="Table Grid")
    for row, sources in zip(table.rows, rows, strict=True):
        for cell, source in zip(row.cells, sources, strict=False):
            _write_inline(cell.paragraphs[0], source)


def write_summary_blocks(document: Document, markup: str) -> None:
    root = fragment_fromstring(markup, create_parent="div")
    for element in root:
        tag = element.tag
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            _write_inline(document.add_heading(level=int(tag[1])), element)
        elif tag in {"ul", "ol"}:
            _write_list(document, element)
        elif tag == "table":
            _write_table(document, element)
        elif tag == "pre":
            paragraph = document.add_paragraph(style="No Spacing")
            run = paragraph.add_run(element.text_content().removesuffix("\n"))
            run.font.name = "Courier New"
        elif tag == "blockquote":
            for block in element:
                _write_inline(document.add_paragraph(style="Quote"), block)
        elif tag != "hr":
            _write_inline(document.add_paragraph(), element)
