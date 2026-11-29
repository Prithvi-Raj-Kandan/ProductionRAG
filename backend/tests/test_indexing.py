"""Embedding runs without fixed sleeps, backs off only on 429, reports progress, and reuses vectors."""

import pytest
from langchain_core.documents import Document

from backend.session_store import create_session
from backend.tests.helpers import text_pdf, upload
from backend.vectorstore_handler import add_chunks, count, dense_search


def _docs(n: int, doc_id: str = "doc-a") -> list[Document]:
    return [
        Document(
            page_content=f"clause {index} about penalties and consent",
            metadata={"doc_id": doc_id, "filename": "a.pdf", "page": 1, "chunk_id": f"{doc_id}:1:{index}"},
        )
        for index in range(n)
    ]


@pytest.fixture
def small_batches(monkeypatch):
    monkeypatch.setenv("EMBED_BATCH_SIZE", "1")
    from backend.config import get_settings

    get_settings.cache_clear()


def test_no_fixed_sleep_between_batches(fake_embeddings, no_sleep, small_batches):
    session_id = create_session()
    add_chunks(session_id, _docs(3))
    assert count(session_id) == 3
    assert no_sleep == []


def test_429_backs_off_and_retries_only_that_batch(monkeypatch, no_sleep, small_batches):
    from backend.tests.fakes import FakeEmbeddings

    embeddings = FakeEmbeddings(fail_with={2: RuntimeError("429 RESOURCE_EXHAUSTED. Please retry in 7.5s.")})
    monkeypatch.setattr("backend.vectorstore_handler.get_embedding_model", lambda: embeddings)
    session_id = create_session()
    add_chunks(session_id, _docs(3))
    assert count(session_id) == 3
    assert len(no_sleep) == 1
    assert no_sleep[0] >= 7.5
    assert embeddings.texts_embedded == 3


def test_non_429_errors_are_not_retried(monkeypatch, no_sleep, small_batches):
    from backend.tests.fakes import FakeEmbeddings

    embeddings = FakeEmbeddings(fail_with={1: ValueError("400 INVALID_ARGUMENT")})
    monkeypatch.setattr("backend.vectorstore_handler.get_embedding_model", lambda: embeddings)
    with pytest.raises(ValueError):
        add_chunks(create_session(), _docs(2))
    assert no_sleep == []


def test_backoff_gives_up_after_max_retries(monkeypatch, no_sleep, small_batches):
    from backend.tests.fakes import FakeEmbeddings

    monkeypatch.setenv("EMBED_MAX_RETRIES", "3")
    from backend.config import get_settings

    get_settings.cache_clear()
    always = {call: RuntimeError("429 quota exceeded") for call in range(1, 20)}
    monkeypatch.setattr("backend.vectorstore_handler.get_embedding_model", lambda: FakeEmbeddings(fail_with=always))
    with pytest.raises(RuntimeError):
        add_chunks(create_session(), _docs(1))
    assert len(no_sleep) == 3
    assert no_sleep == sorted(no_sleep)


def test_progress_is_reported_per_batch(fake_embeddings, no_sleep, small_batches):
    seen = []
    add_chunks(create_session(), _docs(3), on_progress=lambda done, total: seen.append((done, total)))
    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_status_shows_batch_progress(client, fake_embeddings, no_sleep, small_batches):
    session_id = create_session()
    payload = text_pdf("Section 15 sets a penalty of ten thousand rupees for false complaints. " * 40)
    assert upload(client, session_id, payload).status_code == 202
    doc = client.get(f"/sessions/{session_id}").json()["docs"][0]
    assert doc["status"] == "ready"
    assert doc["progress"]["total"] >= 2
    assert doc["progress"]["done"] == doc["progress"]["total"]


def test_same_pdf_in_new_chat_reuses_embeddings(client, fake_embeddings, no_sleep):
    payload = text_pdf("Consent must be free, specific, informed and unambiguous. " * 30)
    first = create_session()
    assert upload(client, first, payload).status_code == 202
    embedded_once = fake_embeddings.texts_embedded
    assert embedded_once > 0

    second = create_session()
    assert upload(client, second, payload).status_code == 202
    assert fake_embeddings.texts_embedded == embedded_once
    assert count(second) == count(first)
    assert dense_search(second, "consent", k=1)


def test_reuse_ignores_vectors_from_a_different_embedding_model(client, fake_embeddings, no_sleep, monkeypatch):
    payload = text_pdf("Data fiduciaries must notify breaches without delay. " * 30)
    assert upload(client, create_session(), payload).status_code == 202
    embedded_once = fake_embeddings.texts_embedded

    monkeypatch.setenv("EMBEDDING_MODEL", "some-other-embedding-model")
    from backend.config import get_settings

    get_settings.cache_clear()
    assert upload(client, create_session(), payload).status_code == 202
    assert fake_embeddings.texts_embedded == 2 * embedded_once
