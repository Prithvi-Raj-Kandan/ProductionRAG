"""Hybrid search refuses weak matches and still answers a comparison from the docs that match."""

import uuid

import pytest
from langchain_core.documents import Document

from backend.session_store import create_session, set_doc_status
from backend.vectorstore_handler import add_chunks


def _ready(session_id: str, doc_id: str, filename: str, text: str) -> None:
    add_chunks(
        session_id,
        [
            Document(
                page_content=text,
                metadata={"doc_id": doc_id, "filename": filename, "page": 1, "chunk_id": f"{doc_id}:1:0"},
            )
        ],
    )
    set_doc_status(session_id, doc_id, {"filename": filename, "status": "ready", "chunks": 1})


def test_low_rerank_score_skips_the_llm(client, fake_embeddings, fake_reranker, fake_llm):
    session_id = create_session()
    _ready(session_id, "doc-a", "a.pdf", "The penalty clause is unrelated to football.")
    fake_reranker.scores = {"penalty": 0.05}
    response = client.post("/chat", json={"session_id": session_id, "question": "Who won the 2022 World Cup?", "history": []})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] == []
    assert body["ungrounded"] is False
    assert "couldn't find that" in body["answer"].lower()
    assert fake_llm.calls == []


def test_comparison_answers_supported_docs_only(client, fake_embeddings, fake_reranker, fake_llm):
    session_id = create_session()
    _ready(session_id, "doc-a", "A.pdf", "supported clause about consent")
    _ready(session_id, "doc-b", "B.pdf", "nothing useful about the other statute")
    fake_reranker.scores = {"supported clause": 0.9, "nothing useful": 0.05}
    fake_llm.reply = "They differ on consent. [1] B.pdf had nothing relevant."
    response = client.post(
        "/chat",
        json={"session_id": session_id, "question": "How do the two acts differ?", "history": []},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["unsupported_docs"] == ["B.pdf"]
    assert body["sources"]
    assert fake_llm.calls


def test_rerank_model_comes_from_env(client, fake_embeddings, fake_reranker, monkeypatch):
    monkeypatch.setenv("RERANK_MODEL", "rerank-multilingual-v3.0")
    from backend.config import get_settings

    get_settings.cache_clear()
    session_id = create_session()
    _ready(session_id, "doc-a", "a.pdf", "consent requirements are listed here")
    fake_reranker.scores = {"consent": 0.01}
    response = client.post("/chat", json={"session_id": session_id, "question": "What is consent?", "history": []})
    assert response.status_code == 200
    assert fake_reranker.models_used == ["rerank-multilingual-v3.0"]


def test_default_rerank_model_is_sent_to_cohere(client, fake_embeddings, fake_reranker):
    session_id = create_session()
    _ready(session_id, "doc-a", "a.pdf", "consent requirements are listed here")
    fake_reranker.scores = {"consent": 0.01}
    response = client.post("/chat", json={"session_id": session_id, "question": "What is consent?", "history": []})
    assert response.status_code == 200
    assert fake_reranker.models_used == ["rerank-english-v3.0"]


def test_default_gate_and_candidate_counts(monkeypatch):
    monkeypatch.delenv("RERANK_MIN_SCORE", raising=False)
    from backend.config import Settings, get_settings
    from backend.retrieval import _select

    get_settings.cache_clear()
    settings = Settings()
    assert settings.RERANK_MIN_SCORE == pytest.approx(0.05)
    assert settings.HYBRID_K >= 15
    assert settings.RERANK_MAX_N >= 8

    scored = [
        (0.817, Document(page_content="p3", metadata={"page": 3, "chunk_id": "d:3:0"})),
        (0.0724, Document(page_content="p16", metadata={"page": 16, "chunk_id": "d:16:0"})),
        (0.0678, Document(page_content="p4", metadata={"page": 4, "chunk_id": "d:4:0"})),
        (0.0657, Document(page_content="p3b", metadata={"page": 3, "chunk_id": "d:3:1"})),
        (0.0373, Document(page_content="p2 definition of Data Fiduciary", metadata={"page": 2, "chunk_id": "d:2:0"})),
    ]
    kept = _select(scored)
    assert [doc.metadata["page"] for doc in kept] == [3, 16, 4, 3, 2]


@pytest.mark.parametrize(
    "question",
    [
        "How are the two acts different?",
        "What is different between A.pdf and B.pdf?",
        "How is A.pdf compared to B.pdf?",
    ],
)
def test_comparison_regex_matches_different_and_compared(question):
    from backend.retrieval import _plan_heuristic

    docs = [{"doc_id": "doc-a", "filename": "A.pdf"}, {"doc_id": "doc-b", "filename": "B.pdf"}]
    plan = _plan_heuristic(question, docs)
    assert plan.is_comparison is True
    assert [sub["doc_id"] for sub in plan.sub_queries] == ["doc-a", "doc-b"]


def test_embedding_failure_during_search_sets_degraded_and_logs_warning(
    client, fake_embeddings, fake_reranker, fake_llm, events, caplog, monkeypatch
):
    import logging

    session_id = create_session()
    _ready(session_id, "doc-a", "a.pdf", "consent must be free specific informed and unambiguous")
    fake_reranker.scores = {"consent": 0.9}

    def _broken_embed_query(_text: str):
        raise RuntimeError("503 embedding service unavailable")

    monkeypatch.setattr(fake_embeddings, "embed_query", _broken_embed_query)
    with caplog.at_level(logging.WARNING):
        response = client.post("/chat", json={"session_id": session_id, "question": "consent requirements", "history": []})
    assert response.status_code == 200
    body = response.json()
    assert body["degraded"] is True
    assert any(record.levelname == "WARNING" for record in caplog.records)
    assert any(event.get("event") == "dense_search_degraded" for event in events)
