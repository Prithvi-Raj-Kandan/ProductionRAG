"""Extract one labeled document per PDF page, then split so chunks keep that label.

Tables are read row by row. Wrapped cells are joined, and text blocks that sit on
top of a table are dropped so a schedule row is not repeated.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re

import pdfplumber
import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import get_settings
from backend.errors import FileTooLargeError, NoExtractableTextError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

_FILENAME_SAFE = re.compile(r"[^A-Za-z0-9._ -]+")
_WHITESPACE = re.compile(r"\s+")
# Word-column table detection, in PDF points.
_COLUMN_GAP_PT = 15
_ROW_TOLERANCE_PT = 3
_ANCHOR_PT = 4
_MIN_TABLE_ROWS = 4
_MAX_ROW_GAP = 2


def compute_doc_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf(data: bytes, filename: str, content_type: str | None) -> None:
    """Reject the wrong type, anything over the size cap, and unreadable PDFs."""
    settings = get_settings()
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(data) > limit:
        raise FileTooLargeError()
    if not (filename or "").lower().endswith(".pdf") or content_type != "application/pdf":
        raise UnsupportedFileTypeError()
    if not data.startswith(b"%PDF-"):
        raise UnsupportedFileTypeError()
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise NoExtractableTextError("Could not read this PDF.") from exc
    try:
        if getattr(pdf, "needs_pass", False) or getattr(pdf, "is_encrypted", False):
            raise NoExtractableTextError("This PDF is encrypted.")
        chars = 0
        for page in pdf:
            chars += len((page.get_text("text") or "").strip())
            if chars >= settings.MIN_EXTRACTED_CHARS:
                break
        if chars < settings.MIN_EXTRACTED_CHARS:
            raise NoExtractableTextError()
    finally:
        pdf.close()


def safe_filename(filename: str) -> str:
    base = os.path.basename((filename or "").replace("\\", "/"))
    cleaned = _FILENAME_SAFE.sub("", base).strip(" .")
    return cleaned or "document.pdf"


def extract_pages(data: bytes, doc_id: str, filename: str) -> list[Document]:
    filename = safe_filename(filename)
    pdf = pymupdf.open(stream=data, filetype="pdf")
    plumber = pdfplumber.open(io.BytesIO(data))
    pages: list[Document] = []
    try:
        for index, page in enumerate(pdf):
            plumber_page = plumber.pages[index] if index < len(plumber.pages) else None
            tables = _tables_for_page(page, plumber_page, index + 1)
            text = _merge_page(page, tables)
            pages.append(
                Document(
                    page_content=text,
                    metadata={"doc_id": doc_id, "filename": filename, "page": index + 1},
                )
            )
    finally:
        plumber.close()
        pdf.close()
    return pages


def split_pages(pages: list[Document]) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(pages)
    seen: dict[tuple[str, int], int] = {}
    for chunk in chunks:
        doc_id = chunk.metadata["doc_id"]
        page = int(chunk.metadata["page"])
        chunk.metadata["page"] = page
        index = seen.get((doc_id, page), 0)
        seen[(doc_id, page)] = index + 1
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{doc_id}:{page}:{index}"
    return chunks


def describe_page(data: bytes, page_number: int) -> str:
    """Plain-text report for one 1-based page. Used by the debug script."""
    pdf = pymupdf.open(stream=data, filetype="pdf")
    plumber = pdfplumber.open(io.BytesIO(data))
    try:
        page = pdf[page_number - 1]
        plumber_page = plumber.pages[page_number - 1]
        tables = _tables_for_page(page, plumber_page, page_number)
        lines = [
            f"page {page_number}",
            "",
            "raw PyMuPDF text:",
            page.get_text("text") or "",
            "",
            f"tables: {len(tables)}",
        ]
        for bbox, rows in tables:
            lines.append(f"bbox={tuple(round(v, 1) for v in bbox)}")
            for row in rows:
                lines.append(" | ".join(cell for cell in row if cell))
        lines.extend(["", "merged page text:"])
        merged = _merge_page(page, tables)
        for number, line in enumerate(merged.splitlines(), start=1):
            lines.append(f"{number:03d} {line}")
        return "\n".join(lines)
    finally:
        plumber.close()
        pdf.close()


def _tables_for_page(fitz_page, plumber_page, page_number: int) -> list[tuple]:
    """Ruled lines, then PyMuPDF, then word columns. Stops at the first that yields a usable table.

    The text strategy only runs on pages whose words line up in columns. On prose
    it would turn every line into a row of word fragments.
    """
    strategies = []
    if plumber_page is not None:
        strategies.append(("pdfplumber-lines", lambda: _plumber_tables(plumber_page, None)))
    strategies.append(("pymupdf", lambda: _pymupdf_tables(fitz_page)))
    strategies.append(("text", lambda: _text_tables(fitz_page) if _looks_tabular(fitz_page) else []))
    for name, run in strategies:
        usable = [(bbox, rows) for bbox, rows in run() if _usable(rows)]
        if usable:
            logger.debug("page %s table strategy %s (%s tables)", page_number, name, len(usable))
            return usable
    return []


def _word_rows(fitz_page) -> list[list[tuple]]:
    """Words grouped into visual lines by baseline, each line sorted left to right."""
    words = sorted(fitz_page.get_text("words") or [], key=lambda word: (word[3], word[0]))
    rows: list[list[tuple]] = []
    for word in words:
        if rows and abs(rows[-1][-1][3] - word[3]) <= _ROW_TOLERANCE_PT:
            rows[-1].append(word)
        else:
            rows.append([word])
    return [sorted(row, key=lambda word: word[0]) for row in rows]


def _row_cells(row: list[tuple]) -> list[tuple]:
    """Split one line into cells wherever the gap between words is wider than a column gap."""
    cells = []
    current = [row[0]]
    for previous, word in zip(row, row[1:]):
        if word[0] - previous[2] > _COLUMN_GAP_PT:
            cells.append(current)
            current = []
        current.append(word)
    cells.append(current)
    return [
        (min(w[0] for w in cell), min(w[1] for w in cell), max(w[2] for w in cell), max(w[3] for w in cell), " ".join(w[4] for w in cell))
        for cell in cells
    ]


def _column_layout(fitz_page) -> tuple[list[list[tuple]], list[int], list[bool]]:
    """Cells per line, the shared column starts, and which lines align to three or more of them."""
    rows = [_row_cells(row) for row in _word_rows(fitz_page)]
    counts: dict[int, int] = {}
    for cells in rows:
        if len(cells) >= 3:
            for anchor in {round(cell[0] / _ANCHOR_PT) for cell in cells}:
                counts[anchor] = counts.get(anchor, 0) + 1
    anchors = sorted(anchor for anchor, seen in counts.items() if seen >= 3)
    anchor_set = set(anchors)
    aligned = [sum(1 for cell in cells if round(cell[0] / _ANCHOR_PT) in anchor_set) >= 3 for cells in rows]
    return rows, anchors, aligned


def _looks_tabular(fitz_page) -> bool:
    _rows, _anchors, aligned = _column_layout(fitz_page)
    return sum(aligned) >= _MIN_TABLE_ROWS


def _text_tables(fitz_page) -> list[tuple]:
    """Tables from word columns. Cells are whole words, so a word is never split across cells."""
    rows, anchors, aligned = _column_layout(fitz_page)
    if not anchors:
        return []
    tables = []
    for start, end in _aligned_runs(aligned):
        grid = []
        for cells in rows[start : end + 1]:
            line = [""] * len(anchors)
            for x0, _y0, _x1, _y1, text in cells:
                column = max(0, sum(1 for anchor in anchors if anchor * _ANCHOR_PT <= x0 + _ANCHOR_PT) - 1)
                line[column] = f"{line[column]} {text}".strip()
            grid.append(line)
        region = [cell for cells in rows[start : end + 1] for cell in cells]
        bbox = (min(c[0] for c in region), min(c[1] for c in region), max(c[2] for c in region), max(c[3] for c in region))
        normalized = _normalize_rows(grid)
        if normalized:
            tables.append((bbox, normalized))
    return tables


def _aligned_runs(aligned: list[bool]) -> list[tuple[int, int]]:
    """Index ranges of aligned lines, allowing short wrapped-cell gaps, with enough lines to be a table."""
    runs = []
    start = last = None
    count = 0
    for index, is_aligned in enumerate(aligned):
        if not is_aligned:
            continue
        if last is not None and index - last - 1 > _MAX_ROW_GAP:
            if count >= _MIN_TABLE_ROWS:
                runs.append((start, last))
            start, count = None, 0
        if start is None:
            start = index
        last = index
        count += 1
    if start is not None and count >= _MIN_TABLE_ROWS:
        runs.append((start, last))
    return runs


def _plumber_tables(plumber_page, settings: dict | None) -> list[tuple]:
    found = plumber_page.find_tables(table_settings=settings) if settings else plumber_page.find_tables()
    tables = []
    for table in found:
        rows = _normalize_rows(table.extract() or [])
        if rows:
            tables.append((table.bbox, rows))
    return tables


def _pymupdf_tables(fitz_page) -> list[tuple]:
    found = fitz_page.find_tables()
    tables = []
    for table in getattr(found, "tables", []) or []:
        rows = _normalize_rows(table.extract() or [])
        if rows:
            tables.append((tuple(table.bbox), rows))
    return tables


def _normalize_rows(rows: list) -> list[list[str]]:
    """Collapse wrapped lines and stitch continuation rows onto the row above."""
    merged: list[list[str]] = []
    for raw in rows:
        cells = [_clean_cell(cell) for cell in raw]
        if not any(cells):
            continue
        if merged and not cells[0]:
            previous = merged[-1]
            width = max(len(previous), len(cells))
            previous.extend([""] * (width - len(previous)))
            cells.extend([""] * (width - len(cells)))
            for index, cell in enumerate(cells):
                if cell:
                    previous[index] = f"{previous[index]} {cell}".strip()
            continue
        merged.append(cells)
    return merged


def _clean_cell(value) -> str:
    return _WHITESPACE.sub(" ", str(value or "")).strip()


def _usable(rows: list[list[str]]) -> bool:
    """Text-strategy detection often slices words into single letters. Reject that."""
    if not rows:
        return False
    width = max(len(row) for row in rows)
    if width <= 4:
        return True
    lengths = sorted(len(cell) for row in rows for cell in row if cell)
    if not lengths:
        return False
    return lengths[len(lengths) // 2] >= 12


def _merge_page(fitz_page, tables: list[tuple]) -> str:
    boxes = [bbox for bbox, _rows in tables]
    pieces: list[tuple[float, str]] = []
    for block in fitz_page.get_text("blocks", sort=True) or []:
        if len(block) < 5:
            continue
        if len(block) > 6 and block[6] != 0:
            continue
        x0, y0, x1, y1, text = block[:5]
        if not str(text).strip():
            continue
        if any(_intersects((x0, y0, x1, y1), bbox) for bbox in boxes):
            continue
        pieces.append((y0, str(text).strip()))
    for bbox, rows in tables:
        lines = [" | ".join(cell for cell in row if cell) for row in rows]
        rendered = "\n".join(line for line in lines if line.strip())
        if rendered:
            pieces.append((bbox[1], rendered))
    pieces.sort(key=lambda item: item[0])
    return "\n".join(text for _, text in pieces if text)


def _intersects(left: tuple, right: tuple) -> bool:
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    return x1 - x0 > 1 and y1 - y0 > 1
