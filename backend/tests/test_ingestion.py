"""RAG2-301. Page and file labels are attached before splitting, so chunks inherit them."""

import hashlib

import fitz

from backend.pdf_handler import compute_doc_id, extract_pages, split_pages


def _pdf_bytes() -> bytes:
    document = fitz.open()
    for page_number in (1, 2, 3):
        page = document.new_page()
        y = 72
        for line in range(30):
            page.insert_text(
                (72, y),
                f"PAGE_{page_number}_MARKER line {line} " + ("alpha beta gamma " * 8),
            )
            y += 16
    payload = document.tobytes()
    document.close()
    return payload


def test_doc_id_is_sha256_of_bytes():
    data = b"%PDF-1.4 same bytes"
    assert compute_doc_id(data) == hashlib.sha256(data).hexdigest()


def test_same_bytes_same_doc_id_regardless_of_filename():
    data = _pdf_bytes()
    first = extract_pages(data, compute_doc_id(data), "one.pdf")
    second = extract_pages(data, compute_doc_id(data), "two.pdf")
    assert first[0].metadata["doc_id"] == second[0].metadata["doc_id"]


def test_chunks_inherit_the_page_they_came_from():
    data = _pdf_bytes()
    doc_id = compute_doc_id(data)
    chunks = split_pages(extract_pages(data, doc_id, "act.pdf"))
    assert len(chunks) >= 3
    for page_number in (1, 2, 3):
        marked = [chunk for chunk in chunks if f"PAGE_{page_number}_MARKER" in chunk.page_content]
        assert marked, f"page {page_number} marker missing"
        assert all(chunk.metadata["page"] == page_number for chunk in marked)
    for chunk in chunks:
        assert chunk.metadata["doc_id"] == doc_id
        assert chunk.metadata["filename"] == "act.pdf"
        assert chunk.metadata["page"] in (1, 2, 3)
        assert chunk.metadata["chunk_id"]


def test_chunk_ids_are_deterministic_and_unique():
    data = _pdf_bytes()
    doc_id = compute_doc_id(data)

    def ids():
        return [chunk.metadata["chunk_id"] for chunk in split_pages(extract_pages(data, doc_id, "act.pdf"))]

    first = ids()
    second = ids()
    assert first == second
    assert len(first) == len(set(first))


def test_filename_cannot_escape_the_directory():
    data = _pdf_bytes()
    pages = extract_pages(data, compute_doc_id(data), "../../evil.pdf")
    assert pages[0].metadata["filename"] == "evil.pdf"
