import io
from unittest.mock import MagicMock, patch

import docx
import pytest
from openpyxl import Workbook

from app.loaders import UnsupportedFileType, load_document


def test_text_and_markdown():
    assert load_document("a.txt", "Hello wörld".encode())[0].text == "Hello wörld"
    assert load_document("notes.MD", b"# Title\nBody")[0].text == "# Title\nBody"


def test_text_in_legacy_encoding():
    assert load_document("a.txt", "café".encode("cp1252"))[0].text == "café"


def test_docx_paragraphs_headings_and_tables():
    document = docx.Document()
    document.add_paragraph("Intro paragraph.")
    document.add_heading("Deadlines", level=1)
    document.add_paragraph("File before 1 May.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Form", "Deadline"
    table.cell(1, 0).text, table.cell(1, 1).text = "M-form", "1 July"
    buffer = io.BytesIO()
    document.save(buffer)

    sections = load_document("guide.docx", buffer.getvalue())
    assert sections[0].text == "Intro paragraph."
    assert sections[1].location == "Deadlines"
    assert "File before 1 May." in sections[1].text
    assert "M-form | 1 July" in sections[1].text


def test_pdf_pages_get_page_numbers():
    pages = [MagicMock(), MagicMock(), MagicMock()]
    pages[0].extract_text.return_value = "First page."
    pages[1].extract_text.return_value = None
    pages[2].extract_text.return_value = "Third page."
    with patch("pypdf.PdfReader") as reader:
        reader.return_value.pages = pages
        sections = load_document("report.pdf", b"%PDF-fake")
    assert [(s.text, s.location) for s in sections] == [("First page.", "page 1"), ("Third page.", "page 3")]


def test_csv_rows_become_labelled_text():
    data = b"name,amount\nAlice,10\nBob,20\n"
    [section] = load_document("data.csv", data)
    assert "name: Alice; amount: 10" in section.text
    assert section.location == "rows 2-3"


def test_xlsx_sheets():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Costs"
    sheet.append(["item", "price"])
    sheet.append(["desk", 120])
    buffer = io.BytesIO()
    workbook.save(buffer)
    [section] = load_document("book.xlsx", buffer.getvalue())
    assert section.text == "item: desk; price: 120"
    assert section.location == "sheet Costs, rows 2-2"


def test_html_drops_scripts_and_keeps_text():
    html = b"<html><head><title>x</title><script>evil()</script></head><body><h1>Title</h1><p>Some  text</p></body></html>"
    [section] = load_document("page.html", html)
    assert section.text == "Title\nSome text"


def test_unsupported_extension():
    with pytest.raises(UnsupportedFileType):
        load_document("image.png", b"\x89PNG")
