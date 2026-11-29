"""RAG2-602. Sources come only from [n] markers the answer actually used."""

from langchain_core.documents import Document

from backend.rag_chain import REFUSAL, build_result, extract_citations, is_refusal


def _chunks() -> list[Document]:
    rows = [
        ("doc-a", "a.pdf", 2),
        ("doc-b", "b.pdf", 5),
        ("doc-c", "c.pdf", 9),
    ]
    chunks = []
    for index, (doc_id, filename, page) in enumerate(rows, start=1):
        chunks.append(
            Document(
                page_content=f"chunk {index}",
                metadata={"doc_id": doc_id, "filename": filename, "page": page, "chunk_id": f"{doc_id}:{page}:0"},
            )
        )
    return chunks


def test_citations_keep_first_use_order_and_metadata():
    sources = extract_citations("See [2] and also [2, 3].", _chunks())
    assert [source["n"] for source in sources] == [2, 3]
    assert sources[0]["filename"] == "b.pdf"
    assert sources[0]["page"] == 5
    assert sources[1]["doc_id"] == "doc-c"


def test_out_of_range_markers_are_ignored():
    sources = extract_citations("Nothing here [9] or [0].", _chunks())
    assert sources == []


def test_refusal_match_is_loose():
    assert is_refusal(REFUSAL)
    assert is_refusal("  i couldn't find that in the uploaded documents  ")
    assert is_refusal("I couldn't find that in the uploaded documents!")
    assert is_refusal(REFUSAL[:-1])
    assert is_refusal(REFUSAL + ".")
    assert not is_refusal(REFUSAL + " The penalty is high.")


def test_refusal_has_no_sources_and_is_not_ungrounded():
    result = build_result("  I couldn't find that in the uploaded documents. ", _chunks())
    assert result["sources"] == []
    assert result["ungrounded"] is False


def test_uncited_answer_is_ungrounded():
    for answer in ("The penalty is high.", "See [9]."):
        result = build_result(answer, _chunks())
        assert result["sources"] == []
        assert result["ungrounded"] is True


def test_cited_answer_is_grounded():
    result = build_result("The penalty is ten thousand rupees. [1]", _chunks())
    assert result["ungrounded"] is False
    assert [source["n"] for source in result["sources"]] == [1]


def test_invalid_citation_marker_is_ignored_when_valid_citation_exists():
    result = build_result("The penalty is ten thousand rupees [1] and see also [99] or [1, 42].", _chunks())
    assert result["ungrounded"] is False
    assert [source["n"] for source in result["sources"]] == [1]
    assert "[99]" not in result["answer"]
    assert "42" not in result["answer"]
    assert "[1]" in result["answer"]


def test_refusal_does_not_echo_unsupported_documents():
    echoed = f"{REFUSAL}\n\nUnsupported documents: B.pdf had nothing relevant."
    for raw in (REFUSAL, echoed, f"B.pdf had nothing relevant. {REFUSAL}"):
        result = build_result(raw, _chunks(), unsupported_docs=["B.pdf"])
        assert result["answer"] == REFUSAL
        assert result["ungrounded"] is False
        assert result["sources"] == []
        assert result["unsupported_docs"] == []
