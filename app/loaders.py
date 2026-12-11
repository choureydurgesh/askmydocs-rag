"""Turn uploaded files into plain text sections.

Each loader returns a list of ``Section`` objects. A section is a piece of
text plus a human-readable location (a page, a sheet, a heading), which is
shown next to citations so the user can find the passage in the original.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable


@dataclass
class Section:
    text: str
    location: str = ""


class UnsupportedFileType(ValueError):
    pass


# --- Plain text -------------------------------------------------------------

def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_text(data: bytes) -> list[Section]:
    return [Section(_decode(data))]


# --- PDF --------------------------------------------------------------------

def load_pdf(data: bytes) -> list[Section]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    sections = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(text, f"page {number}"))
    return sections


# --- Word -------------------------------------------------------------------

def load_docx(data: bytes) -> list[Section]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(io.BytesIO(data))
    sections: list[Section] = []
    heading = ""
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append(Section(text, heading))
        buffer.clear()

    # Walk paragraphs and tables in document order.
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = paragraph.text.strip()
            if not text:
                continue
            style = (paragraph.style.name if paragraph.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                flush()
                heading = text
            buffer.append(text)
        elif tag == "tbl":
            table = Table(child, document)
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                # Merged cells repeat; drop consecutive duplicates.
                deduped = [c for i, c in enumerate(cells) if c and (i == 0 or c != cells[i - 1])]
                if deduped:
                    buffer.append(" | ".join(deduped))
    flush()
    return sections


# --- HTML -------------------------------------------------------------------

class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "table"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def load_html(data: bytes) -> list[Section]:
    parser = _HTMLText()
    parser.feed(_decode(data))
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    return [Section("\n".join(line for line in lines if line))]


# --- Spreadsheets -----------------------------------------------------------

ROWS_PER_SECTION = 40


def _rows_to_sections(rows: list[list[str]], label: str) -> list[Section]:
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return []
    header, body = rows[0], rows[1:] or []
    sections = []
    if not body:
        return [Section(" | ".join(header), label)]
    for start in range(0, len(body), ROWS_PER_SECTION):
        lines = []
        for row in body[start:start + ROWS_PER_SECTION]:
            pairs = [f"{h or f'col{i + 1}'}: {v}" for i, (h, v) in enumerate(zip(header, row)) if str(v).strip()]
            lines.append("; ".join(pairs))
        first, last = start + 2, min(start + ROWS_PER_SECTION, len(body)) + 1
        where = f"{label}, rows {first}-{last}" if label else f"rows {first}-{last}"
        sections.append(Section("\n".join(lines), where))
    return sections


def load_csv(data: bytes) -> list[Section]:
    text = _decode(data)
    try:
        dialect = csv.Sniffer().sniff(text[:4096])
    except csv.Error:
        dialect = csv.excel
    rows = [list(r) for r in csv.reader(io.StringIO(text), dialect)]
    return _rows_to_sections(rows, "")


def load_xlsx(data: bytes) -> list[Section]:
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    sections = []
    for sheet in workbook.worksheets:
        rows = [["" if v is None else str(v) for v in row] for row in sheet.iter_rows(values_only=True)]
        sections.extend(_rows_to_sections(rows, f"sheet {sheet.title}"))
    workbook.close()
    return sections


# --- Dispatch ---------------------------------------------------------------

LOADERS: dict[str, Callable[[bytes], list[Section]]] = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_text,
    ".md": load_text,
    ".markdown": load_text,
    ".rst": load_text,
    ".json": load_text,
    ".html": load_html,
    ".htm": load_html,
    ".csv": load_csv,
    ".xlsx": load_xlsx,
}

SUPPORTED_EXTENSIONS = sorted(LOADERS)


def load_document(filename: str, data: bytes) -> list[Section]:
    """Extract text sections from a file's bytes, choosing a loader by extension."""
    extension = Path(filename).suffix.lower()
    loader = LOADERS.get(extension)
    if loader is None:
        raise UnsupportedFileType(
            f"'{extension or filename}' files are not supported. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return [s for s in loader(data) if s.text.strip()]
