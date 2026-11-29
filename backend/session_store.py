"""Per-session manifest and UUID checks. Session ids never become raw path segments."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path

from backend.config import get_settings
from backend.errors import InvalidSessionIdError, SessionNotFoundError

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not _UUID_RE.match(session_id):
        raise InvalidSessionIdError()
    try:
        parsed = uuid.UUID(session_id)
    except ValueError:
        raise InvalidSessionIdError()
    if str(parsed) != session_id:
        raise InvalidSessionIdError()
    return session_id


def session_dir(session_id: str) -> Path:
    """Directory for one session's uploads. The id is a canonical UUID, so it cannot traverse."""
    session_id = validate_session_id(session_id)
    root = Path(get_settings().resolved_upload_dir()).resolve()
    path = (root / session_id).resolve()
    if root != path and root not in path.parents:
        raise InvalidSessionIdError()
    return path


def manifest_path(session_id: str) -> Path:
    session_id = validate_session_id(session_id)
    return Path(get_settings().resolved_data_dir()) / "sessions" / session_id / "manifest.json"


def create_session() -> str:
    session_id = str(uuid.uuid4())
    _write_manifest(session_id, {"docs": {}, "version": 0})
    return session_id


def session_exists(session_id: str) -> bool:
    validate_session_id(session_id)
    return manifest_path(session_id).is_file()


def get_status(session_id: str) -> dict:
    if not session_exists(session_id):
        raise SessionNotFoundError()
    data = _read_manifest(session_id)
    docs = data.get("docs", {})
    ready = any(doc.get("status") == "ready" for doc in docs.values())
    return {
        "session_id": session_id,
        "ready": ready,
        "docs": docs,
        "version": data.get("version", 0),
    }


def ready_doc_ids(session_id: str) -> list[str]:
    status = get_status(session_id)
    return [doc_id for doc_id, doc in status["docs"].items() if doc.get("status") == "ready"]


def indexing_filenames(session_id: str) -> list[str]:
    status = get_status(session_id)
    names = []
    for doc in status["docs"].values():
        if doc.get("status") in {"queued", "extracting", "processing"}:
            names.append(doc.get("filename") or "")
    return names


def set_doc_status(session_id: str, doc_id: str, fields: dict) -> dict:
    """Update one doc. A deleted session stays deleted: this never recreates the manifest."""
    validate_session_id(session_id)
    with _lock(session_id):
        if not manifest_path(session_id).is_file():
            raise SessionNotFoundError()
        data = _read_manifest(session_id)
        current = dict(data.setdefault("docs", {}).get(doc_id, {}))
        current.update(fields)
        data["docs"][doc_id] = current
        data["version"] = int(data.get("version", 0)) + 1
        _write_manifest(session_id, data)
        return current


def remove_doc(session_id: str, doc_id: str) -> None:
    validate_session_id(session_id)
    with _lock(session_id):
        if not manifest_path(session_id).is_file():
            return
        data = _read_manifest(session_id)
        data.setdefault("docs", {}).pop(doc_id, None)
        data["version"] = int(data.get("version", 0)) + 1
        _write_manifest(session_id, data)


def mark_interrupted() -> None:
    """A restart cannot finish an embed that was in flight. Mark those docs failed."""
    root = Path(get_settings().resolved_data_dir()) / "sessions"
    if not root.is_dir():
        return
    for manifest in root.glob("*/manifest.json"):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        changed = False
        for doc in data.get("docs", {}).values():
            if doc.get("status") in {"queued", "extracting", "processing"}:
                doc["status"] = "failed"
                doc["error"] = "interrupted"
                changed = True
        if changed:
            temporary = manifest.with_suffix(f".{uuid.uuid4().hex}.tmp")
            temporary.write_text(json.dumps(data), encoding="utf-8")
            os.replace(temporary, manifest)


def delete_session(session_id: str) -> None:
    validate_session_id(session_id)
    with _lock(session_id):
        folder = manifest_path(session_id).parent
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)


def _lock(session_id: str) -> threading.Lock:
    with _locks_guard:
        if session_id not in _locks:
            _locks[session_id] = threading.Lock()
        return _locks[session_id]


def _read_manifest(session_id: str) -> dict:
    path = manifest_path(session_id)
    if not path.is_file():
        return {"docs": {}, "version": 0}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(session_id: str, data: dict) -> None:
    path = manifest_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data), encoding="utf-8")
    os.replace(temporary, path)
