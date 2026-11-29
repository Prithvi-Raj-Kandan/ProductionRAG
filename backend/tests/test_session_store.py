"""RAG2-201. Session ids are canonical UUIDs and never become filesystem paths."""

import json
import threading
import uuid
from pathlib import Path

import pytest

from backend.session_store import (
    create_session,
    get_status,
    session_dir,
    session_exists,
    set_doc_status,
    validate_session_id,
)


def test_accepts_canonical_uuid():
    session_id = str(uuid.uuid4())
    assert validate_session_id(session_id) == session_id


@pytest.mark.parametrize(
    "raw",
    ["../victim", "..%2f..", "", "abc123", "{%s}" % "a" * 8],
)
def test_rejects_non_uuid(raw):
    from backend.errors import InvalidSessionIdError

    with pytest.raises(InvalidSessionIdError):
        validate_session_id(raw)


def test_rejects_uppercase_and_braced_uuid():
    from backend.errors import InvalidSessionIdError

    canonical = str(uuid.uuid4())
    with pytest.raises(InvalidSessionIdError):
        validate_session_id(canonical.upper())
    with pytest.raises(InvalidSessionIdError):
        validate_session_id("{" + canonical + "}")


def test_session_dir_stays_inside_upload_root():
    from backend.config import get_settings

    session_id = str(uuid.uuid4())
    path = session_dir(session_id)
    root = Path(get_settings().UPLOAD_DIR).resolve()
    assert path == (root / session_id).resolve()
    assert root in path.parents


def test_manifest_round_trip_and_concurrent_writes(isolated_env):
    session_id = create_session()
    assert session_exists(session_id)

    errors = []

    def _write(index: int):
        try:
            set_doc_status(
                session_id,
                f"doc{index}",
                {"filename": f"f{index}.pdf", "status": "ready", "chunks": index},
            )
        except Exception as exc:  # pragma: no cover - recorded for the assertion
            errors.append(exc)

    threads = [threading.Thread(target=_write, args=(i,)) for i in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    status = get_status(session_id)
    assert len(status["docs"]) == 10

    from backend.session_store import manifest_path

    reloaded = json.loads(manifest_path(session_id).read_text(encoding="utf-8"))
    assert set(reloaded["docs"]) == {f"doc{i}" for i in range(10)}


def test_traversal_session_id_is_400_and_does_not_touch_sibling(client, isolated_env):
    sibling = Path(isolated_env).parent / "victim"
    sibling.mkdir()
    marker = sibling / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    upload = client.post(
        "/upload_pdf",
        data={"session_id": "../victim"},
        files=[("files", ("note.pdf", b"%PDF-1.4\n", "application/pdf"))],
    )
    cleanup = client.request("DELETE", "/cleanup", params={"session_id": "../victim"})

    assert upload.status_code == 400
    assert cleanup.status_code == 400
    assert marker.read_text(encoding="utf-8") == "safe"
    assert not (sibling / "note.pdf").exists()


@pytest.mark.parametrize("raw", ["", "abc123", "..%2fvictim"])
def test_bad_session_query_returns_400(client, raw):
    response = client.get("/status", params={"session_id": raw})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_session_id"


def test_unknown_uuid_is_404(client):
    missing = str(uuid.uuid4())
    response = client.get(f"/sessions/{missing}")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "session_not_found"
