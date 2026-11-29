"""Persistent Chroma collections, one per session, plus the per-doc BM25 cache.

Every Chroma call holds `_chroma_lock` shared. Deleting a session holds it
exclusively, because on Windows the client keeps a deleted collection's files
open until the client itself is closed.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import threading
import time
from contextlib import closing, contextmanager

import chromadb
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from backend.config import get_settings
from backend.errors import is_rate_limited
from backend.obs import emit, redact, stage

_client: chromadb.api.ClientAPI | None = None
_client_path: str | None = None
_embedding_model = None
_bm25_guard = threading.Lock()
_bm25_cache: dict[str, dict] = {}
_DIGIT_COMMA = re.compile(r"(?<=\d),(?=\d)")
_PUNCTUATION = re.compile(r"[^\w\s₹]", re.UNICODE)
_SEGMENT_DIR = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_RETRY_HINT = re.compile(r"retry(?:[ _]?delay|[ _]in|[ _]after)?['\"]?\s*[:=]?\s*['\"]?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_sleep = time.sleep


class JobCancelled(Exception):
    """The session or document was deleted while its embedding job was running."""


class _SharedExclusiveLock:
    def __init__(self):
        self._cond = threading.Condition()
        self._readers = 0
        self._writer = False

    @contextmanager
    def shared(self):
        with self._cond:
            while self._writer:
                self._cond.wait()
            self._readers += 1
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                if not self._readers:
                    self._cond.notify_all()

    @contextmanager
    def exclusive(self):
        with self._cond:
            while self._writer or self._readers:
                self._cond.wait()
            self._writer = True
        try:
            yield
        finally:
            with self._cond:
                self._writer = False
                self._cond.notify_all()


_chroma_lock = _SharedExclusiveLock()

# Job cancellation. A doc job is current while its generation matches; deleting
# the doc bumps the generation, deleting the session marks it dead.
_jobs_guard = threading.Lock()
_job_generation: dict[tuple[str, str], int] = {}
_dead_sessions: set[str] = set()


def start_job(session_id: str, doc_id: str) -> int:
    with _jobs_guard:
        _dead_sessions.discard(session_id)
        generation = _job_generation.get((session_id, doc_id), 0) + 1
        _job_generation[(session_id, doc_id)] = generation
        return generation


def cancel_doc_job(session_id: str, doc_id: str) -> None:
    with _jobs_guard:
        key = (session_id, doc_id)
        _job_generation[key] = _job_generation.get(key, 0) + 1


def cancel_session_jobs(session_id: str) -> None:
    with _jobs_guard:
        _dead_sessions.add(session_id)
        for key in [key for key in _job_generation if key[0] == session_id]:
            _job_generation.pop(key, None)


def job_is_current(session_id: str, doc_ids, generation: int | None) -> bool:
    with _jobs_guard:
        if session_id in _dead_sessions:
            return False
        if generation is None:
            return True
        return all(_job_generation.get((session_id, doc_id)) == generation for doc_id in doc_ids)


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        settings = get_settings()
        if not settings.GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY is not set.")
        _embedding_model = GoogleGenerativeAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            google_api_key=settings.GOOGLE_API_KEY,
        )
    return _embedding_model


def _close_client() -> None:
    global _client, _client_path
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    try:
        from chromadb.api.shared_system_client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
    except Exception:
        pass
    _client = None
    _client_path = None


def reset_client() -> None:
    """Close the cached client so the next call reopens the on-disk database."""
    global _embedding_model
    with _chroma_lock.exclusive():
        _close_client()
    _embedding_model = None
    clear_bm25_cache()


def get_client() -> chromadb.api.ClientAPI:
    global _client, _client_path
    path = get_settings().resolved_chroma_dir()
    if _client is not None and _client_path != path:
        _close_client()
    if _client is None:
        os.makedirs(path, exist_ok=True)
        _client = chromadb.PersistentClient(path=path)
        _client_path = path
    return _client


def collection_name(session_id: str) -> str:
    return "s_" + session_id.replace("-", "")


def _collection(session_id: str, create: bool = False):
    client = get_client()
    name = collection_name(session_id)
    if create:
        return client.get_or_create_collection(name, metadata={"embedding_model": get_settings().EMBEDDING_MODEL})
    try:
        return client.get_collection(name)
    except Exception:
        return None


def has_doc(session_id: str, doc_id: str) -> bool:
    with _chroma_lock.shared():
        collection = _collection(session_id)
        if collection is None:
            return False
        return bool(collection.get(where={"doc_id": doc_id}, limit=1).get("ids"))


def count(session_id: str) -> int:
    with _chroma_lock.shared():
        collection = _collection(session_id)
        return int(collection.count()) if collection is not None else 0


def dense_search(session_id: str, query: str, k: int, where: dict | None = None) -> list[Document]:
    vector = get_embedding_model().embed_query(query)
    with _chroma_lock.shared():
        collection = _collection(session_id)
        if collection is None or collection.count() == 0:
            return []
        found = collection.query(
            query_embeddings=[vector],
            n_results=k,
            where=where,
            include=["documents", "metadatas"],
        )
    texts = (found.get("documents") or [[]])[0]
    metadatas = (found.get("metadatas") or [[]])[0]
    return [Document(page_content=text or "", metadata=dict(meta or {})) for text, meta in zip(texts, metadatas)]


def add_chunks(session_id: str, docs: list[Document], generation: int | None = None, on_progress=None) -> int:
    """Embed in batches, reusing vectors other sessions already hold for the same chunk text.

    Raises JobCancelled once the session or doc is deleted. Nothing is written after that.
    """
    if not docs:
        return 0
    settings = get_settings()
    prepared = [_scalar_metadata(doc) for doc in docs]
    doc_ids = sorted({str(doc.metadata.get("doc_id", "")) for doc in prepared})
    batch_size = max(1, settings.EMBED_BATCH_SIZE)
    total = (len(prepared) + batch_size - 1) // batch_size
    reusable = _reusable_vectors(session_id, prepared)

    for index in range(total):
        batch = prepared[index * batch_size : (index + 1) * batch_size]
        _ensure_current(session_id, doc_ids, generation)
        with stage("embed_batch", batch=index + 1, batches=total, chunks=len(batch)) as info:
            missing = [doc for doc in batch if doc.metadata["chunk_id"] not in reusable]
            fresh = _embed_with_backoff([doc.page_content for doc in missing], session_id, doc_ids, generation) if missing else []
            vectors = dict(zip((doc.metadata["chunk_id"] for doc in missing), fresh))
            info.update(reused=len(batch) - len(missing), embedded=len(missing))
            with _chroma_lock.shared():
                _ensure_current(session_id, doc_ids, generation)
                _collection(session_id, create=True).upsert(
                    ids=[doc.metadata["chunk_id"] for doc in batch],
                    embeddings=[reusable.get(doc.metadata["chunk_id"]) or vectors[doc.metadata["chunk_id"]] for doc in batch],
                    documents=[doc.page_content for doc in batch],
                    metadatas=[doc.metadata for doc in batch],
                )
        if on_progress is not None:
            on_progress(index + 1, total)

    grouped: dict[str, list[Document]] = {}
    for doc in prepared:
        grouped.setdefault(str(doc.metadata.get("doc_id", "")), []).append(doc)
    with stage("bm25_rebuild", chunks=len(prepared), docs=len(grouped)):
        for doc_id, doc_chunks in grouped.items():
            on_doc_added(session_id, doc_id, doc_chunks, still_valid=lambda: job_is_current(session_id, doc_ids, generation))
    return len(prepared)


def _ensure_current(session_id: str, doc_ids, generation: int | None) -> None:
    if not job_is_current(session_id, doc_ids, generation):
        raise JobCancelled()


def _embed_with_backoff(texts: list[str], session_id: str, doc_ids, generation: int | None) -> list[list[float]]:
    settings = get_settings()
    attempt = 0
    while True:
        try:
            return get_embedding_model().embed_documents(texts)
        except Exception as exc:
            if not is_rate_limited(exc) or attempt >= settings.EMBED_MAX_RETRIES:
                raise
            delay = _retry_delay(exc, attempt)
            emit("embed_backoff", attempt=attempt + 1, delay_s=delay, reason=redact(str(exc)))
            _sleep(delay)
            _ensure_current(session_id, doc_ids, generation)
            attempt += 1


def _retry_delay(exc: BaseException, attempt: int) -> float:
    settings = get_settings()
    delay = min(settings.EMBED_BACKOFF_MAX_S, settings.EMBED_BACKOFF_BASE_S * (2**attempt))
    hint = _RETRY_HINT.search(str(exc))
    if hint:
        delay = max(delay, min(float(hint.group(1)), settings.EMBED_BACKOFF_MAX_S))
    return delay


def _reusable_vectors(session_id: str, docs: list[Document]) -> dict[str, list[float]]:
    """Vectors for identical chunk ids and text in other sessions embedded with the same model."""
    wanted = {doc.metadata["chunk_id"]: doc.page_content for doc in docs}
    model = get_settings().EMBEDDING_MODEL
    own = collection_name(session_id)
    found: dict[str, list[float]] = {}
    with _chroma_lock.shared():
        for collection in get_client().list_collections():
            if collection.name == own or not collection.name.startswith("s_"):
                continue
            if (collection.metadata or {}).get("embedding_model") != model:
                continue
            missing = [chunk_id for chunk_id in wanted if chunk_id not in found]
            if not missing:
                break
            got = collection.get(ids=missing, include=["embeddings", "documents"])
            for chunk_id, vector, text in zip(got.get("ids") or [], got.get("embeddings") if got.get("embeddings") is not None else [], got.get("documents") or []):
                if vector is not None and text == wanted.get(chunk_id):
                    found[chunk_id] = [float(value) for value in vector]
    if found:
        emit("embed_reuse", reused=len(found), chunks=len(wanted))
    return found


def delete_doc(session_id: str, doc_id: str) -> None:
    cancel_doc_job(session_id, doc_id)
    with _chroma_lock.shared():
        collection = _collection(session_id)
        if collection is not None:
            collection.delete(where={"doc_id": doc_id})
    on_doc_deleted(session_id, doc_id)


def delete_session(session_id: str) -> int:
    """Drop the collection and its folder on disk. Returns how many folders were removed."""
    cancel_session_jobs(session_id)
    with _bm25_guard:
        _bm25_cache.pop(session_id, None)
    with _chroma_lock.exclusive():
        try:
            get_client().delete_collection(collection_name(session_id))
        except Exception:
            pass
        path = _client_path or get_settings().resolved_chroma_dir()
        _close_client()
        removed = _sweep(path)
    with _bm25_guard:
        _bm25_cache.pop(session_id, None)
    return removed


def delete_session_data(session_id: str) -> int:
    return delete_session(session_id)


def sweep_orphan_segments() -> int:
    """Remove index folders that no collection references. Safe to run at startup."""
    with _chroma_lock.exclusive():
        path = _client_path or get_settings().resolved_chroma_dir()
        _close_client()
        return _sweep(path)


def _sweep(path: str) -> int:
    database = os.path.join(path, "chroma.sqlite3")
    if not os.path.isfile(database):
        return 0
    try:
        with closing(sqlite3.connect(database)) as connection:
            live = {row[0] for row in connection.execute("SELECT id FROM segments")}
    except sqlite3.Error as exc:
        emit("chroma_sweep_skipped", reason=redact(str(exc)))
        return 0
    removed = 0
    for entry in os.scandir(path):
        if entry.is_dir() and _SEGMENT_DIR.match(entry.name) and entry.name not in live:
            try:
                shutil.rmtree(entry.path)
                removed += 1
            except OSError as exc:
                emit("chroma_sweep_error", folder=entry.name, reason=redact(str(exc)))
    if removed:
        emit("chroma_sweep", removed=removed)
    return removed


def bm25_preprocess(text: str) -> list[str]:
    """Lowercase, drop punctuation, and keep commas that belong to a number."""
    lowered = text.lower()
    lowered = _DIGIT_COMMA.sub("", lowered)
    cleaned = _PUNCTUATION.sub(" ", lowered)
    return [token for token in cleaned.split() if token]


def clear_bm25_cache() -> None:
    with _bm25_guard:
        _bm25_cache.clear()


def on_doc_added(session_id: str, doc_id: str, chunks: list[Document], still_valid=None) -> None:
    with _bm25_guard:
        if still_valid is not None and not still_valid():
            return
        cache = _cache_for(session_id)
        existing = cache["docs"].get(doc_id, {}).get("chunks", [])
        merged = _merge_chunks(existing, chunks)
        cache["docs"][doc_id] = {"chunks": merged, "retriever": _build_bm25(merged)}
        cache["combined"].clear()
        _store_combined(cache, list(cache["docs"]))
        cache["version"] += 1


def on_doc_deleted(session_id: str, doc_id: str) -> None:
    with _bm25_guard:
        cache = _bm25_cache.get(session_id)
        if cache is None:
            return
        cache["docs"].pop(doc_id, None)
        cache["combined"].clear()
        if cache["docs"]:
            _store_combined(cache, list(cache["docs"]))
        cache["version"] += 1


def get_bm25(session_id: str, doc_id: str | None = None, allowed_doc_ids: list[str] | None = None):
    with _bm25_guard:
        if session_id not in _bm25_cache:
            _load_bm25_from_chroma(session_id)
        cache = _cache_for(session_id)
        if doc_id is not None:
            entry = cache["docs"].get(doc_id)
            if entry is None:
                return _build_bm25([])
            return entry["retriever"]
        ids = list(cache["docs"]) if allowed_doc_ids is None else list(allowed_doc_ids)
        key = frozenset(ids)
        if key not in cache["combined"]:
            _store_combined(cache, ids)
        return cache["combined"].get(key)


def _cache_for(session_id: str) -> dict:
    if session_id not in _bm25_cache:
        _bm25_cache[session_id] = {"docs": {}, "combined": {}, "version": 0}
    return _bm25_cache[session_id]


def _build_bm25(docs: list[Document]):
    if not docs:
        return None
    retriever = BM25Retriever.from_documents(docs, preprocess_func=bm25_preprocess)
    retriever.k = max(1, get_settings().HYBRID_K)
    return retriever


def _store_combined(cache: dict, doc_ids: list[str]) -> None:
    chunks: list[Document] = []
    for doc_id in doc_ids:
        entry = cache["docs"].get(doc_id)
        if entry:
            chunks.extend(entry["chunks"])
    cache["combined"][frozenset(doc_ids)] = _build_bm25(chunks)


def _merge_chunks(existing: list[Document], incoming: list[Document]) -> list[Document]:
    by_id = {doc.metadata.get("chunk_id"): doc for doc in existing}
    for doc in incoming:
        by_id[doc.metadata.get("chunk_id")] = doc
    return list(by_id.values())


def _load_bm25_from_chroma(session_id: str) -> None:
    with _chroma_lock.shared():
        collection = _collection(session_id)
        raw = collection.get(include=["documents", "metadatas"]) if collection is not None else {}
    grouped: dict[str, list[Document]] = {}
    for text, metadata in zip(raw.get("documents") or [], raw.get("metadatas") or []):
        meta = metadata or {}
        grouped.setdefault(str(meta.get("doc_id", "")), []).append(Document(page_content=text or "", metadata=meta))
    cache = {"docs": {}, "combined": {}, "version": 0}
    with stage("bm25_rebuild", chunks=sum(len(chunks) for chunks in grouped.values()), docs=len(grouped), source="chroma"):
        for doc_id, chunks in grouped.items():
            cache["docs"][doc_id] = {"chunks": chunks, "retriever": _build_bm25(chunks)}
        if cache["docs"]:
            _store_combined(cache, list(cache["docs"]))
    _bm25_cache[session_id] = cache


def _scalar_metadata(doc: Document) -> Document:
    metadata = {}
    for key, value in doc.metadata.items():
        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value
        elif value is not None:
            metadata[key] = str(value)
    return Document(page_content=doc.page_content, metadata=metadata)
