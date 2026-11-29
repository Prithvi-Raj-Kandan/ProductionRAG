"""Structured stage events: one JSON line each, tied together by a short request id.

Events carry ids, counts, scores, filenames and page numbers. They never carry
document text, and every error reason goes through `redact` first.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import time
import uuid
from contextlib import contextmanager

logger = logging.getLogger("rag.events")

_request_id: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")
_stage_totals: contextvars.ContextVar[dict | None] = contextvars.ContextVar("stage_totals", default=None)

_KEY_PARAM = re.compile(r"(?i)\b(key|api_key|apikey|token|authorization)=([^&\s'\"]+)")
_GOOGLE_KEY = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_MAX_REASON_CHARS = 300


class _DropAfcFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "AFC is enabled" not in record.getMessage()


def configure() -> None:
    """Send events to stderr as bare JSON lines, separate from uvicorn's text logs."""
    afc_logger = logging.getLogger("google_genai.models")
    afc_logger.setLevel(logging.WARNING)
    if not any(isinstance(f, _DropAfcFilter) for f in afc_logger.filters):
        afc_logger.addFilter(_DropAfcFilter())
    if any(getattr(handler, "_rag_events", False) for handler in logger.handlers):
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler._rag_events = True
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def start_request(request_id: str | None = None) -> str:
    """Bind a request id and a fresh per-stage timing table to the current context."""
    rid = request_id or uuid.uuid4().hex[:8]
    _request_id.set(rid)
    _stage_totals.set({})
    return rid


def current_request_id() -> str:
    return _request_id.get()


def stage_totals() -> dict[str, float]:
    return dict(_stage_totals.get() or {})


def redact(text: str) -> str:
    from backend.config import get_settings

    settings = get_settings()
    for secret in (settings.GOOGLE_API_KEY, settings.GEMINI_API_KEY, settings.COHERE_API_KEY):
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    text = _GOOGLE_KEY.sub("***", text)
    text = _KEY_PARAM.sub(r"\1=***", text)
    return text[:_MAX_REASON_CHARS]


def emit(event: str, **fields) -> None:
    record = {"request_id": _request_id.get(), "event": event}
    record.update({key: value for key, value in fields.items() if value is not None})
    logger.info(json.dumps(record, default=str, ensure_ascii=False))


@contextmanager
def stage(name: str, **counts):
    """Log start, then end with duration_ms, or the error and why. Callers add counts to the yielded dict."""
    info = dict(counts)
    emit("stage_start", stage=name, **info)
    started = time.perf_counter()
    try:
        yield info
    except BaseException as exc:
        elapsed = _elapsed_ms(started)
        _add_total(name, elapsed)
        failed = getattr(exc, "_rag_failed_stage", None)
        if failed is None:
            try:
                exc._rag_failed_stage = name
            except Exception:
                pass
        emit(
            "stage_error",
            stage=name,
            failed_stage=failed or name,
            duration_ms=elapsed,
            error=type(exc).__name__,
            reason=redact(str(exc)),
            **info,
        )
        raise
    elapsed = _elapsed_ms(started)
    _add_total(name, elapsed)
    emit("stage_end", stage=name, duration_ms=elapsed, **info)


def summary(event: str, started: float, **fields) -> None:
    emit(event, duration_ms=_elapsed_ms(started), stages=stage_totals(), **fields)


def short_id(doc_id: str | None) -> str | None:
    return doc_id[:12] if doc_id else None


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)


def _add_total(name: str, elapsed: float) -> None:
    totals = _stage_totals.get()
    if totals is None:
        totals = {}
        _stage_totals.set(totals)
    totals[name] = round(totals.get(name, 0.0) + elapsed, 1)
