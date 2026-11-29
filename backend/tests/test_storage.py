"""RAG2-401. Chunks live in a persistent Chroma collection, one per session."""

import uuid

import fitz
from langchain_core.documents import Document

from backend.session_store import create_session
from backend.vectorstore_handler import (
    add_chunks,
    count,
    delete_doc,
    delete_session,
    dense_search,
    has_doc,
    reset_client,
)


def _pdf_bytes(marker: str) -> bytes:
    document = fitz.open()
    page = document.new_page()
    page.insert_text((72, 72), marker + " " + ("penalty clause " * 5))
    payload = document.tobytes()
    document.close()
    return payload


def _chunks(doc_id: str, filename: str, text: str, n: int = 2) -> list[Document]:
    return [
        Document(
            page_content=f"{text} part {index}",
            metadata={
                "doc_id": doc_id,
                "filename": filename,
                "page": 1,
                "chunk_id": f"{doc_id}:1:{index}",
            },
        )
        for index in range(n)
    ]


def test_readd_same_doc_does_not_grow_the_collection(fake_embeddings):
    session_id = str(uuid.uuid4())
    docs = _chunks("doc-a", "a.pdf", "alpha")
    add_chunks(session_id, docs)
    assert count(session_id) == len(docs)
    assert has_doc(session_id, "doc-a")
    add_chunks(session_id, docs)
    assert count(session_id) == len(docs)


def test_upload_same_pdf_twice_reports_duplicate(client, fake_embeddings):
    session_id = create_session()
    payload = _pdf_bytes("schedule")
    files = [("files", ("act.pdf", payload, "application/pdf"))]
    first = client.post("/upload_pdf", data={"session_id": session_id}, files=files)
    assert first.status_code in (200, 202)
    after_first = count(session_id)
    assert after_first > 0
    second = client.post("/upload_pdf", data={"session_id": session_id}, files=files)
    assert second.status_code in (200, 202)
    body = second.json()
    assert body["docs"][0]["duplicate"] is True
    assert count(session_id) == after_first


def test_delete_doc_keeps_other_docs(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, _chunks("doc-a", "a.pdf", "alpha"))
    add_chunks(session_id, _chunks("doc-b", "b.pdf", "beta", n=3))
    before_b = 3
    delete_doc(session_id, "doc-a")
    assert has_doc(session_id, "doc-a") is False
    assert count(session_id) == before_b
    assert has_doc(session_id, "doc-b")


def test_collection_survives_client_reset(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, _chunks("doc-a", "a.pdf", "persistent penalty"))
    assert count(session_id) == 2
    reset_client()
    assert count(session_id) == 2
    assert dense_search(session_id, "penalty", k=1)


def test_delete_session_drops_the_collection(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, _chunks("doc-a", "a.pdf", "alpha"))
    delete_session(session_id)
    assert count(session_id) == 0


def test_sessions_are_isolated(fake_embeddings):
    left = str(uuid.uuid4())
    right = str(uuid.uuid4())
    add_chunks(left, _chunks("doc-a", "a.pdf", "alpha"))
    add_chunks(right, _chunks("doc-a", "a.pdf", "alpha"))
    delete_doc(left, "doc-a")
    assert count(left) == 0
    assert count(right) == 2
