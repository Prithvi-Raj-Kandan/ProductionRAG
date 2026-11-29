"""Request and response bodies for the v2 API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ChatTurn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class Source(BaseModel):
    n: int
    doc_id: str
    filename: str
    page: int


class ChatResult(BaseModel):
    answer: str
    sources: list[Source] = Field(default_factory=list)
    ungrounded: bool = False
    indexing: list[str] = Field(default_factory=list)
    unsupported_docs: list[str] = Field(default_factory=list)
    degraded: bool = False


class DocStatus(BaseModel):
    doc_id: str
    filename: str
    status: str
    chunks: int = 0
    error: str | None = None
    duplicate: bool = False


class SessionStatus(BaseModel):
    session_id: str
    ready: bool
    docs: list[DocStatus] = Field(default_factory=list)


class UploadDoc(BaseModel):
    doc_id: str
    filename: str
    status: str
    duplicate: bool = False


class UploadAccepted(BaseModel):
    docs: list[UploadDoc]
