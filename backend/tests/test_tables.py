"""RAG2-302. Schedule rows stay on one line, including Gazette tables with no ruled lines."""

import re
from pathlib import Path

import pytest

from backend.pdf_handler import compute_doc_id, extract_pages, split_pages

FIXTURE = Path(__file__).parent / "fixtures" / "DPDP_Act_2023.pdf"
# The Gazette prints the penalty in words. There is no rupee symbol in this PDF.
SECTION_15 = re.compile(r"section\s+15", re.IGNORECASE)
PENALTY = re.compile(r"₹\s*10[,.]?000|ten thousand rupees", re.IGNORECASE)


def _page_21_chunks() -> list:
    data = FIXTURE.read_bytes()
    pages = extract_pages(data, compute_doc_id(data), FIXTURE.name)
    return [chunk for chunk in split_pages(pages) if chunk.metadata["page"] == 21]


def _section_15_lines(chunks) -> list[str]:
    lines = []
    for chunk in chunks:
        for line in chunk.page_content.split("\n"):
            if SECTION_15.search(line) and PENALTY.search(line):
                lines.append(line)
    return lines


def test_dpdp_schedule_row_on_one_line():
    lines = _section_15_lines(_page_21_chunks())
    assert lines, "expected page 21 to contain a single line with section 15 and ₹10,000"


def test_table_text_not_duplicated():
    lines = _section_15_lines(_page_21_chunks())
    assert len(lines) == 1


def test_fallback_used_when_no_ruled_lines(monkeypatch):
    import pdfplumber

    original = pdfplumber.page.Page.find_tables

    def _default_finds_nothing(self, table_settings=None, **kwargs):
        if not table_settings:
            return []
        return original(self, table_settings=table_settings, **kwargs)

    monkeypatch.setattr(pdfplumber.page.Page, "find_tables", _default_finds_nothing)
    lines = _section_15_lines(_page_21_chunks())
    assert lines, "text-strategy or PyMuPDF table fallback should still recover the section 15 row"


# Prose pages are never run through the text strategy.

PROSE_PAGES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20]


def test_prose_pages_are_not_shredded_into_cells():
    data = FIXTURE.read_bytes()
    pages = extract_pages(data, compute_doc_id(data), FIXTURE.name)
    for page in pages:
        if page.metadata["page"] in PROSE_PAGES:
            assert " | " not in page.page_content, f"page {page.metadata['page']} was split into table cells"
    assert "THE GAZETTE OF INDIA EXTRAORDINARY" in pages[1].page_content


def test_text_strategy_never_runs_on_prose_pages(monkeypatch):
    import backend.pdf_handler as handler

    text_strategy_pages = []
    original = handler._text_tables

    def _spy(fitz_page):
        text_strategy_pages.append(fitz_page.number + 1)
        return original(fitz_page)

    monkeypatch.setattr(handler, "_text_tables", _spy)
    data = FIXTURE.read_bytes()
    extract_pages(data, compute_doc_id(data), FIXTURE.name)
    assert not set(text_strategy_pages) & set(PROSE_PAGES)


def test_stops_at_the_first_strategy_that_works(monkeypatch):
    import io

    import pdfplumber
    import pymupdf

    import backend.pdf_handler as handler

    calls = []
    monkeypatch.setattr(handler, "_pymupdf_tables", lambda page: calls.append("pymupdf") or [])
    monkeypatch.setattr(handler, "_looks_tabular", lambda page: calls.append("looks_tabular") or True)
    data = FIXTURE.read_bytes()
    pdf = pymupdf.open(stream=data, filetype="pdf")
    plumber = pdfplumber.open(io.BytesIO(data))
    try:
        tables = handler._tables_for_page(pdf[0], plumber.pages[0], 1)
    finally:
        plumber.close()
        pdf.close()
    assert tables, "page 1 has a ruled table that pdfplumber's default strategy finds"
    assert calls == []


def test_unruled_table_is_still_found_by_the_text_strategy(monkeypatch):
    import pymupdf

    import backend.pdf_handler as handler

    document = pymupdf.open()
    page = document.new_page()
    rows = [
        ("Breach", "Section", "Penalty"),
        ("Failure to protect data", "8(5)", "Rs 250 crore"),
        ("Failure to notify breach", "8(6)", "Rs 200 crore"),
        ("Obligations for children", "9", "Rs 200 crore"),
        ("Duties of data principal", "15", "Rs 10,000"),
        ("Any other breach", "-", "Rs 50 crore"),
    ]
    y = 72
    for row in rows:
        for x, text in zip((72, 260, 400), row):
            page.insert_text((x, y), text, fontsize=10)
        y += 16
    payload = document.tobytes()
    document.close()

    monkeypatch.setattr(handler, "_pymupdf_tables", lambda page: [])
    text = extract_pages(payload, compute_doc_id(payload), "unruled.pdf")[0].page_content
    assert "Duties of data principal | 15 | Rs 10,000" in text
