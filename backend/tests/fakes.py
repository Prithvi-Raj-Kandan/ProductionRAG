"""Deterministic stand-ins for Gemini, Cohere, and the embedding API."""

from __future__ import annotations

import hashlib
from typing import Iterable

from langchain_core.messages import AIMessage, AIMessageChunk


class FakeEmbeddings:
    """Hash text into a stable vector. Same text always maps to the same vector.

    `texts_embedded` counts every text sent to embed_documents. `fail_with` maps a
    1-based embed_documents call number to the exception that call raises.
    """

    def __init__(self, fail_with: dict[int, BaseException] | None = None):
        self.texts_embedded = 0
        self.document_calls = 0
        self.fail_with = dict(fail_with or {})
        self.before_call = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        if self.before_call is not None:
            self.before_call(self.document_calls)
        failure = self.fail_with.get(self.document_calls)
        if failure is not None:
            raise failure
        self.texts_embedded += len(texts)
        return [self._vec(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).digest()
        return [byte / 255 for byte in digest]


class FakeReranker:
    """Scores by scripted map first, then by token overlap with the query.

    Construct with `scores={substring: score}` to force the confidence gate.
    `calls` records each (query, documents) pair.
    """

    def __init__(self, scores: dict[str, float] | None = None):
        self.scores = scores or {}
        self.calls: list[tuple[str, list[str]]] = []
        self.models_used: list[str] = []

    def rerank(self, *, model: str, query: str, documents: Iterable[str], top_n: int | None = None) -> list[dict]:
        """Same keyword-only shape as cohere.ClientV2.rerank, where `model` is required."""
        docs = list(documents)
        self.models_used.append(model)
        self.calls.append((query, docs))
        ranked = []
        for index, doc in enumerate(docs):
            score = self._score(query, doc)
            ranked.append({"index": index, "relevance_score": score})
        ranked.sort(key=lambda item: item["relevance_score"], reverse=True)
        if top_n is not None:
            ranked = ranked[:top_n]
        return ranked

    def _score(self, query: str, doc: str) -> float:
        for needle, score in self.scores.items():
            if needle in doc:
                return score
        query_terms = set(query.lower().split())
        if not query_terms:
            return 0.0
        doc_terms = set(doc.lower().split())
        return len(query_terms & doc_terms) / len(query_terms)


class FakeLLM:
    """Returns scripted replies and counts every call. Never touches the network.

    `blocks=True` mimics Gemini 3, which returns content as a list of typed blocks
    instead of a string. `error` is raised by every call when set.
    """

    def __init__(self, reply: str = "The penalty is ten thousand rupees. [1]", blocks: bool = False):
        self.reply = reply
        self.blocks = blocks
        self.error: BaseException | None = None
        self.fail_models: dict[str, BaseException] = {}
        self.calls: list[object] = []
        self.models_used: list[str] = []
        self.streams: list[list[str]] = []
        self._active_model: str | None = None

    def for_model(self, model: str | None = None):
        self._active_model = model
        return self

    def _raise_if_needed(self) -> None:
        model = self._active_model or ""
        if model:
            self.models_used.append(model)
        failure = self.fail_models.get(model) or self.error
        if failure is not None:
            raise failure

    def invoke(self, messages):
        self.calls.append(messages)
        self._raise_if_needed()
        return AIMessage(content=self._content(self.reply))

    def stream(self, messages):
        self.calls.append(messages)
        self._raise_if_needed()
        parts = _chunks(self.reply)
        self.streams.append(parts)
        for part in parts:
            yield AIMessageChunk(content=self._content(part))

    async def astream(self, messages):
        self.calls.append(messages)
        self._raise_if_needed()
        parts = _chunks(self.reply)
        self.streams.append(parts)
        for part in parts:
            yield AIMessageChunk(content=self._content(part))

    def _content(self, text: str):
        if not self.blocks:
            return text
        return [{"type": "text", "text": text, "extras": {"signature": "abc"}}]


def _chunks(text: str, size: int = 24) -> list[str]:
    if not text:
        return [""]
    return [text[i : i + size] for i in range(0, len(text), size)]
