"""RAG2-402. BM25 is built per document and reused until that document changes."""

import uuid

from langchain_core.documents import Document

from backend.vectorstore_handler import (
    add_chunks,
    bm25_preprocess,
    clear_bm25_cache,
    delete_doc,
    get_bm25,
)


def _doc(doc_id: str, text: str, index: int = 0) -> Document:
    return Document(
        page_content=text,
        metadata={
            "doc_id": doc_id,
            "filename": f"{doc_id}.pdf",
            "page": 1,
            "chunk_id": f"{doc_id}:1:{index}",
        },
    )


def test_preprocess_lowercases_and_strips_punctuation():
    assert bm25_preprocess("Section 15, Penalty!") == ["section", "15", "penalty"]
    assert bm25_preprocess("₹10,000") == ["₹10000"]


def test_query_preprocessing_matches_indexed_text(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "The penalty. is listed in the schedule.")])
    hits = get_bm25(session_id).invoke("PENALTY")
    assert any("penalty" in hit.page_content.lower() for hit in hits)


def test_cache_keeps_a_retriever_per_doc_and_a_combined_one(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "alpha consent rule")])
    add_chunks(session_id, [_doc("doc-b", "beta security rule")])
    alpha_hits = get_bm25(session_id, doc_id="doc-a").invoke("alpha")
    assert alpha_hits
    assert {hit.metadata["doc_id"] for hit in alpha_hits} == {"doc-a"}
    combined = get_bm25(session_id).invoke("rule")
    assert {hit.metadata["doc_id"] for hit in combined} == {"doc-a", "doc-b"}


def test_adding_a_doc_rebuilds_only_that_doc_and_the_combined_index(fake_embeddings, monkeypatch):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "alpha consent")])
    add_chunks(session_id, [_doc("doc-b", "beta security")])
    calls = []

    import backend.vectorstore_handler as store

    original = store.BM25Retriever.from_documents

    def _spy(documents, **kwargs):
        calls.append([doc.metadata["doc_id"] for doc in documents])
        return original(documents, **kwargs)

    monkeypatch.setattr(store.BM25Retriever, "from_documents", _spy)
    add_chunks(session_id, [_doc("doc-c", "gamma penalty")])
    assert len(calls) == 2
    assert calls[0] == ["doc-c"]
    assert set(calls[1]) == {"doc-a", "doc-b", "doc-c"}


def test_delete_rebuilds_only_the_combined_index(fake_embeddings, monkeypatch):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "alpha consent")])
    add_chunks(session_id, [_doc("doc-b", "beta security")])
    calls = []
    import backend.vectorstore_handler as store

    original = store.BM25Retriever.from_documents

    def _spy(documents, **kwargs):
        calls.append(sorted({doc.metadata["doc_id"] for doc in documents}))
        return original(documents, **kwargs)

    monkeypatch.setattr(store.BM25Retriever, "from_documents", _spy)
    delete_doc(session_id, "doc-a")
    assert calls == [["doc-b"]]
    hits = get_bm25(session_id).invoke("alpha")
    assert all(hit.metadata["doc_id"] != "doc-a" for hit in hits)


def test_queries_do_not_rebuild(fake_embeddings, monkeypatch):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "alpha consent")])
    get_bm25(session_id)
    calls = []
    import backend.vectorstore_handler as store

    def _spy(*_args, **_kwargs):
        calls.append(1)
        raise AssertionError("BM25 should not be rebuilt for a repeated query")

    monkeypatch.setattr(store.BM25Retriever, "from_documents", _spy)
    get_bm25(session_id)
    get_bm25(session_id)
    assert calls == []


def test_cold_start_rebuilds_from_chroma(fake_embeddings):
    session_id = str(uuid.uuid4())
    add_chunks(session_id, [_doc("doc-a", "alpha consent"), _doc("doc-b", "beta security", index=0)])
    clear_bm25_cache()
    hits = get_bm25(session_id, doc_id="doc-b").invoke("beta")
    assert hits
    assert hits[0].metadata["doc_id"] == "doc-b"
