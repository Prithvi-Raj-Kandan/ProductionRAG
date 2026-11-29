"""Upload rejects the wrong type, oversized files, and PDFs with no text."""

import fitz

from backend.session_store import create_session, get_status
from backend.vectorstore_handler import count


def _post(client, session_id, filename, payload, content_type="application/pdf"):
    return client.post(
        "/upload_pdf",
        data={"session_id": session_id},
        files=[("files", (filename, payload, content_type))],
    )


def test_renamed_text_file_is_415(client):
    response = _post(client, create_session(), "notes.pdf", b"not a pdf")
    assert response.status_code == 415


def test_oversize_file_is_413(client, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0")
    from backend.config import get_settings

    get_settings.cache_clear()
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), "enough text to pass the text check " * 3)
    payload = document.tobytes()
    document.close()
    response = _post(client, create_session(), "big.pdf", payload)
    assert response.status_code == 413


def test_image_only_pdf_is_422_and_stores_nothing(client):
    session_id = create_session()
    document = fitz.open()
    document.new_page()
    payload = document.tobytes()
    document.close()
    response = _post(client, session_id, "scan.pdf", payload)
    assert response.status_code == 422
    assert count(session_id) == 0
    assert get_status(session_id)["docs"] == {}
