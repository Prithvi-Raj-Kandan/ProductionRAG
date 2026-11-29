"""Slow chat or upload work must not block other requests."""

import inspect
import threading
import time

from langchain_core.documents import Document

from backend.session_store import create_session, set_doc_status
from backend.vectorstore_handler import add_chunks

BLOCKING_ROUTES = {
    ("POST", "/upload_pdf"),
    ("POST", "/chat"),
    ("POST", "/sessions"),
    ("GET", "/status"),
    ("GET", "/sessions/{session_id}"),
    ("DELETE", "/sessions/{session_id}"),
    ("DELETE", "/sessions/{session_id}/documents/{doc_id}"),
}


def test_blocking_routes_are_not_coroutines():
    from backend.main import app

    found = set()
    for route in app.routes:
        for method in getattr(route, "methods", set()) or set():
            key = (method, getattr(route, "path", ""))
            if key in BLOCKING_ROUTES:
                found.add(key)
                assert not inspect.iscoroutinefunction(route.endpoint), f"{key} runs on the event loop"
    assert found == BLOCKING_ROUTES


def test_health_answers_while_chat_is_generating(client, fake_embeddings, fake_reranker, monkeypatch):
    import backend.main as main

    def _slow_generate(*_args, **_kwargs):
        time.sleep(1.5)
        return "Slow answer. [1]"

    monkeypatch.setattr(main, "generate_answer", _slow_generate)
    session_id = create_session()
    add_chunks(
        session_id,
        [Document(page_content="penalty text", metadata={"doc_id": "doc-a", "filename": "a.pdf", "page": 1, "chunk_id": "doc-a:1:0"})],
    )
    set_doc_status(session_id, "doc-a", {"filename": "a.pdf", "status": "ready", "chunks": 1})

    chat = threading.Thread(
        target=lambda: client.post("/chat", json={"session_id": session_id, "question": "penalty text?", "history": []})
    )
    chat.start()
    time.sleep(0.3)
    started = time.perf_counter()
    assert client.get("/health").status_code == 200
    elapsed = time.perf_counter() - started
    chat.join()
    assert elapsed < 0.8, f"/health waited {elapsed:.2f}s behind a blocking chat"
