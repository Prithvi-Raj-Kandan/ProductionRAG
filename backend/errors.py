"""Typed API errors. Routes raise these instead of returning 200 with an error body."""

from __future__ import annotations


class AppError(Exception):
    status = 400
    code = "error"
    default_message = "Request failed."

    def __init__(self, message: str | None = None, retry_after: int | None = None):
        self.message = message or self.default_message
        self.retry_after = retry_after
        super().__init__(self.message)


class NoDocumentsError(AppError):
    status = 400
    code = "no_documents"
    default_message = "Upload a PDF first."


class SessionNotFoundError(AppError):
    status = 404
    code = "session_not_found"
    default_message = "Unknown session."


class InvalidSessionIdError(AppError):
    status = 400
    code = "invalid_session_id"
    default_message = "Session id must be a UUID."


class UnsupportedFileTypeError(AppError):
    status = 415
    code = "unsupported_file_type"
    default_message = "Only PDF files are accepted."


class FileTooLargeError(AppError):
    status = 413
    code = "file_too_large"
    default_message = "File exceeds the upload size limit."


class NoExtractableTextError(AppError):
    status = 422
    code = "no_extractable_text"
    default_message = "No text found -- this looks like a scanned PDF."


class DocumentsNotReadyError(AppError):
    status = 409
    code = "documents_not_ready"
    default_message = "Your documents are still indexing."


class UpstreamOverloadedError(AppError):
    status = 503
    code = "upstream_overloaded"
    default_message = "The model is busy right now. Please retry in a moment."

    def __init__(self, message: str | None = None, retry_after: int = 5):
        super().__init__(message, retry_after=retry_after)


class RateLimitedError(AppError):
    status = 429
    code = "rate_limited"
    default_message = "API rate limit reached. Please try again after some time."

    def __init__(self, message: str | None = None, retry_after: int | None = None):
        super().__init__(message, retry_after=retry_after)


_OVERLOADED = ("503", "504", "unavailable", "overloaded", "deadline_exceeded", "deadline exceeded", "timed out", "timeout")
_RATE_LIMITED = ("429", "quota", "resource_exhausted", "rate limit")


def _chain(exc: BaseException):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def is_overloaded(exc: BaseException) -> bool:
    """429, 503/504, timeouts, and deadline errors all mean 'model busy' to the caller."""
    if is_rate_limited(exc):
        return True
    for item in _chain(exc):
        if isinstance(item, TimeoutError) or "timeout" in type(item).__name__.lower():
            return True
        text = str(item).lower()
        if any(token in text for token in _OVERLOADED):
            return True
    return False


def is_rate_limited(exc: BaseException) -> bool:
    for item in _chain(exc):
        text = str(item).lower()
        if any(token in text for token in _RATE_LIMITED):
            return True
    return False
