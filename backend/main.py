import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import List

# `uvicorn main:app` from this folder does not put the repo root on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import BackgroundTasks, FastAPI, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sse_starlette.sse import EventSourceResponse

from backend import obs
from backend.config import check_api_keys, get_settings
from backend.errors import (
    AppError,
    DocumentsNotReadyError,
    FileTooLargeError,
    NoDocumentsError,
    NoExtractableTextError,
    SessionNotFoundError,
    is_rate_limited,
)
from backend.obs import redact, short_id, stage
from backend.pdf_handler import compute_doc_id, extract_pages, safe_filename, split_pages, validate_pdf
from backend.rag_chain import REFUSAL, build_result, generate_answer, stream_answer
from backend.retrieval import plan_query, retrieve
from backend.schemas import ChatRequest
from backend.session_store import (
    create_session,
    delete_session,
    get_status,
    indexing_filenames,
    mark_interrupted,
    ready_doc_ids,
    remove_doc,
    session_dir,
    session_exists,
    set_doc_status,
    validate_session_id,
)
from backend.vectorstore_handler import (
    JobCancelled,
    add_chunks,
    delete_doc,
    delete_session_data,
    has_doc,
    job_is_current,
    start_job,
    sweep_orphan_segments,
)

obs.configure()
check_api_keys()
app = FastAPI()

settings = get_settings()
allow_origins = [origin.strip() for origin in settings.FRONTEND_ORIGINS.split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Accept"],
    expose_headers=["X-Request-ID"],
)


class RequestLogMiddleware:
    """Gives each request a short id and logs one summary line when the response body is done."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = obs.start_request()
        started = time.perf_counter()
        state = {"status": 500, "logged": False}

        def _summarize():
            if not state["logged"]:
                state["logged"] = True
                obs.summary("request_summary", started, method=scope["method"], path=scope["path"], status=state["status"])

        async def _send(message):
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", request_id.encode())]}
            await send(message)
            # Background tasks run after the body is sent; the request is over for the client.
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                _summarize()

        try:
            await self.app(scope, receive, _send)
        finally:
            _summarize()


app.add_middleware(RequestLogMiddleware)


@app.exception_handler(AppError)
async def handle_app_error(_request, exc: AppError):
    obs.emit(
        "request_error",
        code=exc.code,
        status=exc.status,
        failed_stage=getattr(exc, "_rag_failed_stage", None) or getattr(exc.__cause__, "_rag_failed_stage", None),
    )
    headers = {}
    if exc.retry_after is not None:
        headers["Retry-After"] = str(exc.retry_after)
    return JSONResponse(
        status_code=exc.status,
        content={"error": {"code": exc.code, "message": exc.message}},
        headers=headers,
    )


@app.on_event("startup")
def _recover_interrupted_uploads():
    check_api_keys()
    mark_interrupted()
    sweep_orphan_segments()


def _public_status(session_id: str) -> dict:
    raw = get_status(session_id)
    docs = []
    for doc_id, doc in raw["docs"].items():
        entry = {
            "doc_id": doc_id,
            "filename": doc.get("filename", ""),
            "status": doc.get("status", ""),
            "chunks": doc.get("chunks", 0),
            "error": doc.get("error"),
        }
        if doc.get("batches_total"):
            entry["progress"] = {"done": doc.get("batches_done", 0), "total": doc["batches_total"]}
        docs.append(entry)
    return {"session_id": session_id, "ready": raw["ready"], "docs": docs}


def _require_known_session(session_id: str) -> str:
    validate_session_id(session_id)
    if not session_exists(session_id):
        raise SessionNotFoundError()
    return session_id


def _embed(session_id: str, doc_id: str, chunks: list, generation: int, request_id: str) -> None:
    """Background embed job. Stops quietly once the session or doc is deleted."""
    obs.start_request(request_id)
    started = time.perf_counter()
    outcome = _run_embed(session_id, doc_id, chunks, generation)
    obs.summary("job_summary", started, kind="embed", doc_id=short_id(doc_id), status=outcome, chunks=len(chunks))


def _ingest_pdf(session_id: str, doc_id: str, data: bytes, filename: str, generation: int, request_id: str) -> None:
    """Background extract + split + embed job. Returns the upload route in a few ms."""
    obs.start_request(request_id)
    started = time.perf_counter()
    chunks: list = []
    outcome = "ready"
    try:
        if not job_is_current(session_id, [doc_id], generation):
            raise JobCancelled()
        with stage("extract", doc_id=short_id(doc_id)) as info:
            pages = extract_pages(data, doc_id, filename)
            extracted = sum(len(page.page_content.strip()) for page in pages)
            info.update(pages=len(pages), chars=extracted)
            if extracted < get_settings().MIN_EXTRACTED_CHARS:
                raise NoExtractableTextError()
        if not job_is_current(session_id, [doc_id], generation):
            raise JobCancelled()
        with stage("split", doc_id=short_id(doc_id)) as info:
            chunks = split_pages(pages)
            info["chunks"] = len(chunks)
        set_doc_status(session_id, doc_id, {"pages": len(pages)})
        outcome = _run_embed(session_id, doc_id, chunks, generation)
    except (JobCancelled, SessionNotFoundError):
        outcome = "cancelled"
    except Exception as exc:
        outcome = "failed"
        obs.emit("job_error", doc_id=short_id(doc_id), error=type(exc).__name__, reason=redact(str(exc)))
        message = "rate_limited" if is_rate_limited(exc) else "failed"
        try:
            set_doc_status(session_id, doc_id, {"status": "failed", "error": message})
        except SessionNotFoundError:
            outcome = "cancelled"
    finally:
        obs.summary("job_summary", started, kind="embed", doc_id=short_id(doc_id), status=outcome, chunks=len(chunks))


def _run_embed(session_id: str, doc_id: str, chunks: list, generation: int) -> str:
    try:
        set_doc_status(session_id, doc_id, {"status": "processing", "batches_done": 0})
        add_chunks(
            session_id,
            chunks,
            generation=generation,
            on_progress=lambda done, total: set_doc_status(session_id, doc_id, {"batches_done": done, "batches_total": total}),
        )
        set_doc_status(session_id, doc_id, {"status": "ready", "chunks": len(chunks), "error": None})
        return "ready"
    except (JobCancelled, SessionNotFoundError):
        return "cancelled"
    except Exception as exc:
        obs.emit("job_error", doc_id=short_id(doc_id), error=type(exc).__name__, reason=redact(str(exc)))
        message = "rate_limited" if is_rate_limited(exc) else "failed"
        try:
            set_doc_status(session_id, doc_id, {"status": "failed", "error": message})
        except SessionNotFoundError:
            return "cancelled"
        return "failed"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/sessions")
def open_session():
    session_id = create_session()
    return {"session_id": session_id}


@app.get("/status")
def status(session_id: str):
    return read_session(session_id)


@app.get("/sessions/{session_id}/status")
@app.get("/sessions/{session_id}")
def read_session(session_id: str):
    _require_known_session(session_id)
    return _public_status(session_id)


@app.post("/upload_pdf")
def upload_pdf(background: BackgroundTasks, files: List[UploadFile], session_id: str = Form(...)):
    _require_known_session(session_id)
    settings = get_settings()
    if len(files) > settings.MAX_FILES_PER_UPLOAD:
        raise FileTooLargeError("Too many files in one upload.")
    session_upload_dir = session_dir(session_id)
    os.makedirs(session_upload_dir, exist_ok=True)
    results = []
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    with stage("upload", files=len(files)) as upload_info:
        for file in files:
            filename = safe_filename(file.filename or "document.pdf")
            with stage("validate", filename=filename) as info:
                data = file.file.read(limit + 1)
                info["bytes"] = len(data)
                if len(data) > limit:
                    raise FileTooLargeError()
                validate_pdf(data, file.filename or filename, file.content_type)
                doc_id = compute_doc_id(data)
                info["doc_id"] = short_id(doc_id)
            if has_doc(session_id, doc_id) or _manifest_has(session_id, doc_id):
                results.append({"doc_id": doc_id, "filename": filename, "status": "ready", "duplicate": True})
                continue
            with open(os.path.join(session_upload_dir, f"{doc_id}.pdf"), "wb") as buffer:
                buffer.write(data)
            set_doc_status(
                session_id,
                doc_id,
                {"filename": filename, "status": "extracting", "chunks": 0, "error": None},
            )
            background.add_task(
                _ingest_pdf,
                session_id,
                doc_id,
                data,
                filename,
                start_job(session_id, doc_id),
                obs.current_request_id(),
            )
            results.append({"doc_id": doc_id, "filename": filename, "status": "extracting", "duplicate": False})
        upload_info["queued"] = sum(1 for item in results if not item["duplicate"])
    return JSONResponse(status_code=202, content={"docs": results})


def _manifest_has(session_id: str, doc_id: str) -> bool:
    if not session_exists(session_id):
        return False
    doc = get_status(session_id)["docs"].get(doc_id)
    return bool(doc) and doc.get("status") in {"queued", "extracting", "processing", "ready"}


@app.post("/chat")
def chat(body: ChatRequest, stream: bool = False):
    _require_known_session(body.session_id)
    status = get_status(body.session_id)
    if not status["docs"]:
        raise NoDocumentsError()
    ready = ready_doc_ids(body.session_id)
    if not ready:
        raise DocumentsNotReadyError()
    indexing = indexing_filenames(body.session_id)
    ready_docs = [
        {"doc_id": doc_id, "filename": doc.get("filename", "")}
        for doc_id, doc in status["docs"].items()
        if doc.get("status") == "ready"
    ]
    names = {doc["doc_id"]: doc["filename"] for doc in ready_docs}
    plan = plan_query(body.question, [turn.model_dump() for turn in body.history], ready_docs)
    found = retrieve(body.session_id, plan, ready, names)
    if found.gated:
        payload = build_result(REFUSAL, [], indexing, [], body.session_id, degraded=found.degraded)
        if stream:
            return _events(plan.standalone, payload, tokens=[REFUSAL])
        return payload
    if stream:
        return EventSourceResponse(_token_stream(body.session_id, plan, found, indexing))
    answer = generate_answer(plan.standalone, found.chunks, found.unsupported_docs)
    return build_result(
        answer,
        found.chunks,
        indexing,
        found.unsupported_docs,
        body.session_id,
        degraded=found.degraded,
    )


async def _token_stream(session_id: str, plan, found, indexing):
    yield _event(
        "meta",
        {
            "rewritten_question": plan.standalone,
            "indexing": indexing,
            "unsupported_docs": found.unsupported_docs,
            "degraded": found.degraded,
        },
    )
    parts: list[str] = []
    try:
        async for text in stream_answer(plan.standalone, found.chunks, found.unsupported_docs):
            parts.append(text)
            yield _event("token", {"text": text})
    except AppError as exc:
        obs.emit("request_error", code=exc.code, status=exc.status, failed_stage="generate")
        yield _event("error", {"code": exc.code, "message": exc.message})
        return
    except Exception as exc:
        obs.emit("request_error", code="generation_failed", status=500, failed_stage="generate", reason=redact(str(exc)))
        yield _event("error", {"code": "generation_failed", "message": "The answer could not be generated. Please retry."})
        return
    answer = "".join(parts)
    payload = build_result(
        answer,
        found.chunks,
        indexing,
        found.unsupported_docs,
        session_id,
        degraded=found.degraded,
    )
    yield _event("done", payload)


def _events(standalone: str, payload: dict, tokens: list[str]):
    async def _generate():
        yield _event(
            "meta",
            {
                "rewritten_question": standalone,
                "indexing": payload["indexing"],
                "unsupported_docs": payload["unsupported_docs"],
                "degraded": payload.get("degraded", False),
            },
        )
        for token in tokens:
            yield _event("token", {"text": token})
        yield _event("done", payload)

    return EventSourceResponse(_generate())


def _event(name: str, payload: dict) -> dict:
    return {"event": name, "data": json.dumps(payload)}


@app.delete("/sessions/{session_id}/documents/{doc_id}")
def delete_document(session_id: str, doc_id: str):
    _require_known_session(session_id)
    delete_doc(session_id, doc_id)
    remove_doc(session_id, doc_id)
    return {"message": "Document removed."}


@app.delete("/sessions/{session_id}")
@app.delete("/cleanup")
@app.post("/cleanup")
def cleanup(session_id: str):
    """Stops the session's job first, so nothing is written back after the files are gone."""
    validate_session_id(session_id)
    with stage("cleanup") as info:
        info["chroma_folders_removed"] = delete_session_data(session_id)
        delete_session(session_id)
        folder = session_dir(session_id)
        if os.path.exists(folder):
            shutil.rmtree(folder, ignore_errors=True)
    return {"message": "Session cleaned up."}
