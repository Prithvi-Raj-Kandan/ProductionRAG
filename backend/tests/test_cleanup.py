"""Deleting a session removes everything on disk and stops its background job."""

import os
import re
from pathlib import Path

from langchain_core.documents import Document

from backend.session_store import create_session, get_status, session_exists, set_doc_status
from backend.tests.helpers import text_pdf, upload
from backend.vectorstore_handler import add_chunks, collection_name, count, get_client, has_doc

_UUID_DIR = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _segment_dirs() -> set[str]:
    from backend.config import get_settings

    root = Path(get_settings().resolved_chroma_dir())
    if not root.is_dir():
        return set()
    return {entry.name for entry in root.iterdir() if entry.is_dir() and _UUID_DIR.match(entry.name)}


def _docs(doc_id: str, n: int = 2) -> list[Document]:
    return [
        Document(page_content=f"{doc_id} text {i}", metadata={"doc_id": doc_id, "filename": f"{doc_id}.pdf", "page": 1, "chunk_id": f"{doc_id}:1:{i}"})
        for i in range(n)
    ]


def _collections() -> set[str]:
    return {collection.name for collection in get_client().list_collections()}


def test_delete_session_removes_its_chroma_folder(client, fake_embeddings):
    keep = create_session()
    add_chunks(keep, _docs("keep"))
    baseline = _segment_dirs()
    doomed = create_session()
    add_chunks(doomed, _docs("doomed"))
    assert _segment_dirs() - baseline

    assert client.delete(f"/sessions/{doomed}").status_code == 200
    assert _segment_dirs() == baseline
    assert collection_name(doomed) not in _collections()
    assert count(keep) == 2
    assert has_doc(keep, "keep")


def test_delete_session_removes_uploads_and_manifest(client, fake_embeddings):
    from backend.session_store import manifest_path, session_dir

    session_id = create_session()
    assert upload(client, session_id, text_pdf("Penalty clauses apply to every fiduciary. " * 20)).status_code == 202
    assert session_dir(session_id).is_dir()
    assert client.delete(f"/sessions/{session_id}").status_code == 200
    assert not session_dir(session_id).exists()
    assert not manifest_path(session_id).parent.exists()


def test_new_chat_during_indexing_does_not_bring_the_session_back(client, fake_embeddings, no_sleep, monkeypatch):
    import backend.main as main

    monkeypatch.setenv("EMBED_BATCH_SIZE", "1")
    from backend.config import get_settings

    get_settings.cache_clear()
    session_id = create_session()
    set_doc_status(session_id, "doc-a", {"filename": "a.pdf", "status": "queued"})
    baseline = _segment_dirs()

    def _user_clicks_new_chat(call_number):
        if call_number == 2:
            assert client.delete(f"/sessions/{session_id}").status_code == 200

    fake_embeddings.before_call = _user_clicks_new_chat
    main._embed(session_id, "doc-a", _docs("doc-a", n=4), main.start_job(session_id, "doc-a"), "testjob1")

    assert session_exists(session_id) is False
    assert collection_name(session_id) not in _collections()
    assert _segment_dirs() <= baseline
    assert fake_embeddings.document_calls == 2


def test_deleting_a_doc_during_indexing_cancels_its_job(client, fake_embeddings, no_sleep, monkeypatch):
    import backend.main as main

    monkeypatch.setenv("EMBED_BATCH_SIZE", "1")
    from backend.config import get_settings

    get_settings.cache_clear()
    session_id = create_session()
    set_doc_status(session_id, "doc-a", {"filename": "a.pdf", "status": "queued"})

    def _user_removes_doc(call_number):
        if call_number == 2:
            assert client.delete(f"/sessions/{session_id}/documents/doc-a").status_code == 200

    fake_embeddings.before_call = _user_removes_doc
    main._embed(session_id, "doc-a", _docs("doc-a", n=4), main.start_job(session_id, "doc-a"), "testjob2")

    assert session_exists(session_id)
    assert "doc-a" not in get_status(session_id)["docs"]
    assert has_doc(session_id, "doc-a") is False


def test_status_write_for_a_deleted_session_does_not_recreate_it():
    import pytest

    from backend.errors import SessionNotFoundError
    from backend.session_store import delete_session, manifest_path

    session_id = create_session()
    delete_session(session_id)
    with pytest.raises(SessionNotFoundError):
        set_doc_status(session_id, "doc-a", {"status": "ready"})
    assert not manifest_path(session_id).exists()


def test_upload_to_unknown_session_is_404(client, fake_embeddings):
    import uuid

    response = upload(client, str(uuid.uuid4()), text_pdf("Some text for the PDF. " * 10))
    assert response.status_code == 404


def test_startup_sweeps_leftover_chroma_folders(fake_embeddings):
    from backend.config import get_settings
    from backend.vectorstore_handler import sweep_orphan_segments

    session_id = create_session()
    add_chunks(session_id, _docs("live"))
    live = _segment_dirs()
    leftover = Path(get_settings().resolved_chroma_dir()) / "11111111-2222-4333-8444-555555555555"
    leftover.mkdir()
    (leftover / "data_level0.bin").write_bytes(b"x")

    sweep_orphan_segments()
    assert not leftover.exists()
    assert _segment_dirs() == live
    assert count(session_id) == 2
    assert os.path.isdir(get_settings().resolved_chroma_dir())
