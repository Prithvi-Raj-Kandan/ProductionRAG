"""Isolated data dirs, blocked outbound network, and injectable fakes."""

from __future__ import annotations

import socket

import pytest

from backend.tests.fakes import FakeEmbeddings, FakeLLM, FakeReranker


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(data))
    monkeypatch.setenv("CHROMA_DIR", str(data / "chroma"))
    monkeypatch.setenv("UPLOAD_DIR", str(data / "uploads"))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("COHERE_API_KEY", "test-key")
    monkeypatch.setenv("RERANK_MIN_SCORE", "0.3")
    _clear_settings()
    yield data
    _clear_settings()


@pytest.fixture(autouse=True)
def block_outbound_network(monkeypatch):
    def _blocked(*_args, **_kwargs):
        raise RuntimeError("outbound network is blocked in tests")

    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture
def fake_embeddings(monkeypatch):
    embeddings = FakeEmbeddings()
    _patch("backend.vectorstore_handler", "get_embedding_model", lambda: embeddings, monkeypatch)
    return embeddings


@pytest.fixture
def fake_llm(monkeypatch):
    llm = FakeLLM()
    _patch("backend.rag_chain", "get_llm", lambda model=None: llm.for_model(model), monkeypatch)
    _patch("backend.retrieval", "get_llm", lambda model=None: llm.for_model(model), monkeypatch)
    return llm


@pytest.fixture
def fake_rewrite_llm(monkeypatch):
    llm = FakeLLM(reply='{"standalone": "unused", "is_comparison": false, "sub_queries": []}')
    _patch("backend.retrieval", "get_rewrite_llm", lambda model=None: llm.for_model(model), monkeypatch)
    _patch("backend.rag_chain", "get_rewrite_llm", lambda model=None: llm.for_model(model), monkeypatch)
    return llm


@pytest.fixture
def no_sleep(monkeypatch):
    """Records embed backoff sleeps instead of sleeping."""
    import time
    import types

    import backend.vectorstore_handler as handler

    sleeps: list[float] = []
    monkeypatch.setattr(handler, "_sleep", sleeps.append, raising=False)
    stub = types.SimpleNamespace(sleep=sleeps.append, time=time.time, perf_counter=time.perf_counter, monotonic=time.monotonic)
    monkeypatch.setattr(handler, "time", stub, raising=False)
    return sleeps


@pytest.fixture
def events():
    """Every structured log line emitted during the test, parsed from JSON."""
    import json
    import logging

    captured: list[dict] = []

    class _Collect(logging.Handler):
        def emit(self, record):
            captured.append(json.loads(record.getMessage()))

    logger = logging.getLogger("rag.events")
    handler = _Collect()
    logger.addHandler(handler)
    previous = logger.level
    logger.setLevel(logging.INFO)
    yield captured
    logger.removeHandler(handler)
    logger.setLevel(previous)


@pytest.fixture
def fake_reranker(monkeypatch):
    reranker = FakeReranker()
    _patch("backend.retrieval", "get_reranker", lambda: reranker, monkeypatch)
    return reranker


@pytest.fixture
def client(isolated_env):
    from fastapi.testclient import TestClient

    from backend.main import app

    with TestClient(app) as test_client:
        yield test_client


def _clear_settings():
    try:
        from backend.config import get_settings

        get_settings.cache_clear()
    except Exception:
        return


def _patch(module_name: str, attr: str, value, monkeypatch):
    try:
        __import__(module_name)
    except Exception:
        return
    import sys

    module = sys.modules.get(module_name)
    if module is not None and hasattr(module, attr):
        monkeypatch.setattr(module, attr, value)
