"""Gemini 3 content blocks, rewrite JSON parsing, and the timeout/retry budget."""

import httpx
import pytest
from langchain_core.documents import Document

from backend.session_store import create_session, set_doc_status
from backend.tests.helpers import sse_events
from backend.vectorstore_handler import add_chunks

ANSWER = "The penalty is ten thousand rupees. [1]"


def _ready(session_id: str, doc_id: str = "doc-a", filename: str = "a.pdf", text: str = "the penalty is ten thousand rupees") -> None:
    add_chunks(
        session_id,
        [Document(page_content=text, metadata={"doc_id": doc_id, "filename": filename, "page": 1, "chunk_id": f"{doc_id}:1:0"})],
    )
    set_doc_status(session_id, doc_id, {"filename": filename, "status": "ready", "chunks": 1})


def _ask(client, session_id, question="What is the penalty?", history=None, stream=False):
    return client.post(
        "/chat" + ("?stream=true" if stream else ""),
        json={"session_id": session_id, "question": question, "history": history or []},
    )


# Empty answers: Gemini 3 returns a list of content blocks.


def test_block_content_answer_is_text_not_empty(client, fake_embeddings, fake_reranker, fake_llm):
    fake_llm.blocks = True
    fake_llm.reply = ANSWER
    session_id = create_session()
    _ready(session_id)
    body = _ask(client, session_id).json()
    assert body["answer"] == ANSWER
    assert body["ungrounded"] is False
    assert [source["n"] for source in body["sources"]] == [1]


def test_block_content_stream_is_text_not_empty(client, fake_embeddings, fake_reranker, fake_llm):
    fake_llm.blocks = True
    fake_llm.reply = ANSWER
    session_id = create_session()
    _ready(session_id)
    response = _ask(client, session_id, stream=True)
    events = sse_events(response.text)
    tokens = "".join(data["text"] for name, data in events if name == "token")
    done = [data for name, data in events if name == "done"][0]
    assert tokens == ANSWER
    assert done["answer"] == ANSWER
    assert done["ungrounded"] is False


# Rewrite JSON.


def test_rewrite_parses_fenced_json_in_content_blocks(fake_rewrite_llm):
    from backend.retrieval import plan_query

    fake_rewrite_llm.blocks = True
    fake_rewrite_llm.reply = '```json\n{"standalone": "What is the penalty under section 15?", "is_comparison": false, "sub_queries": []}\n```'
    plan = plan_query(
        "and under section 15?",
        [{"role": "user", "content": "What penalties exist?"}, {"role": "assistant", "content": "Several. [1]"}],
        [{"doc_id": "doc-a", "filename": "a.pdf"}],
    )
    assert plan.standalone == "What is the penalty under section 15?"
    assert fake_rewrite_llm.calls


def test_rewrite_parses_bare_json_with_surrounding_text(fake_rewrite_llm):
    from backend.retrieval import plan_query

    fake_rewrite_llm.reply = 'Here you go: {"standalone": "Define consent.", "is_comparison": false, "sub_queries": []} done'
    plan = plan_query("define it", [{"role": "user", "content": "consent?"}], [{"doc_id": "doc-a", "filename": "a.pdf"}])
    assert plan.standalone == "Define consent."


def test_rewrite_does_not_use_the_answer_model(fake_rewrite_llm, fake_llm):
    from backend.retrieval import plan_query

    fake_rewrite_llm.reply = '{"standalone": "Rewritten?", "is_comparison": false, "sub_queries": []}'
    plan_query("follow up", [{"role": "user", "content": "first"}], [{"doc_id": "doc-a", "filename": "a.pdf"}])
    assert fake_rewrite_llm.calls
    assert fake_llm.calls == []


def test_rewrite_llm_uses_rewrite_model_and_json_mode(monkeypatch):
    monkeypatch.setenv("REWRITE_MODEL", "gemini-rewrite-test")
    monkeypatch.setenv("LLM_MODEL", "gemini-answer-test")
    from backend.config import get_settings

    get_settings.cache_clear()
    from backend.rag_chain import get_rewrite_llm

    llm = get_rewrite_llm()
    assert llm.model.endswith("gemini-rewrite-test")
    assert llm.response_mime_type == "application/json"
    assert llm.thinking_level == "low"
    assert llm.timeout == 15
    assert llm.max_retries == 1


# Hanging queries & model fallback chain: 15s timeout, 1 attempt per model, fallback on 429/503/504/timeout.


def test_answer_llm_has_timeout_retry_cap_and_low_thinking():
    from backend.config import get_settings
    from backend.rag_chain import get_llm

    settings = get_settings()
    assert settings.llm_models() == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]
    assert settings.rewrite_models() == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]
    llm = get_llm()
    assert llm.model.endswith("gemini-3.5-flash-lite")
    assert llm.timeout == 15
    assert llm.max_retries == 1
    assert llm.thinking_level == "low"


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timed out"),
        TimeoutError("deadline"),
        RuntimeError("504 Gateway Timeout. {'status': 'DEADLINE_EXCEEDED'}"),
        RuntimeError("503 UNAVAILABLE. The model is overloaded."),
        RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded."),
    ],
)
def test_upstream_timeouts_return_busy_without_extra_retries(client, fake_embeddings, fake_reranker, fake_llm, error):
    fake_llm.error = error
    session_id = create_session()
    _ready(session_id)
    response = _ask(client, session_id)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "upstream_overloaded"
    assert "busy" in response.json()["error"]["message"].lower()
    assert fake_llm.models_used == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]


def test_generate_falls_back_through_model_chain_and_logs_answering_model(
    client, fake_embeddings, fake_reranker, fake_llm, events
):
    fake_llm.fail_models = {
        "gemini-3.5-flash-lite": RuntimeError("429 RESOURCE_EXHAUSTED"),
        "gemini-3.1-flash-lite": RuntimeError("503 UNAVAILABLE"),
    }
    fake_llm.reply = ANSWER
    session_id = create_session()
    _ready(session_id)
    response = _ask(client, session_id)
    assert response.status_code == 200
    assert response.json()["answer"] == ANSWER
    assert fake_llm.models_used == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3-flash-preview",
    ]
    gen_ends = [e for e in events if e.get("event") == "stage_end" and e.get("stage") == "generate"]
    assert gen_ends and gen_ends[-1]["model"] == "gemini-3-flash-preview"


def test_stream_falls_back_to_next_model_on_timeout(client, fake_embeddings, fake_reranker, fake_llm, events):
    fake_llm.fail_models = {"gemini-3.5-flash-lite": httpx.ReadTimeout("timed out")}
    fake_llm.reply = ANSWER
    session_id = create_session()
    _ready(session_id)
    out = sse_events(_ask(client, session_id, stream=True).text)
    done = [data for name, data in out if name == "done"][0]
    assert done["answer"] == ANSWER
    assert fake_llm.models_used == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    gen_ends = [e for e in events if e.get("event") == "stage_end" and e.get("stage") == "generate"]
    assert gen_ends and gen_ends[-1]["model"] == "gemini-3.1-flash-lite"


def test_rewrite_falls_back_to_next_model_on_429(fake_rewrite_llm, events):
    from backend.retrieval import plan_query

    fake_rewrite_llm.fail_models = {"gemini-3.5-flash-lite": RuntimeError("429 rate limit")}
    fake_rewrite_llm.reply = '{"standalone": "What is the penalty?", "is_comparison": false, "sub_queries": []}'
    plan = plan_query(
        "and the penalty?",
        [{"role": "user", "content": "Section 15"}],
        [{"doc_id": "doc-a", "filename": "a.pdf"}],
    )
    assert plan.standalone == "What is the penalty?"
    assert fake_rewrite_llm.models_used == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    rw_ends = [e for e in events if e.get("event") == "stage_end" and e.get("stage") == "rewrite"]
    assert rw_ends and rw_ends[-1]["model"] == "gemini-3.1-flash-lite"


def test_stream_timeout_sends_busy_error_event(client, fake_embeddings, fake_reranker, fake_llm):
    fake_llm.error = httpx.ReadTimeout("timed out")
    session_id = create_session()
    _ready(session_id)
    events = sse_events(_ask(client, session_id, stream=True).text)
    errors = [data for name, data in events if name == "error"]
    assert errors and errors[0]["code"] == "upstream_overloaded"


def test_stream_unexpected_failure_sends_error_event_not_a_dead_stream(client, fake_embeddings, fake_reranker, fake_llm):
    fake_llm.error = ValueError("bad request")
    session_id = create_session()
    _ready(session_id)
    events = sse_events(_ask(client, session_id, stream=True).text)
    assert [name for name, _ in events][-1] == "error"
