"""Every stage logs one JSON line with request id, stage, duration_ms and counts."""

import httpx

from backend.session_store import create_session
from backend.tests.helpers import text_pdf, upload

SECRET_TEXT = "zebra quokka marmalade"


def _stage_ends(events, stage):
    return [event for event in events if event.get("event") == "stage_end" and event.get("stage") == stage]


def _upload_and_index(client, session_id, text="The penalty for breach of section 15 is ten thousand rupees. " * 8):
    return upload(client, session_id, text_pdf(text + " " + SECRET_TEXT))


def test_upload_logs_each_stage_with_one_request_id(client, fake_embeddings, events):
    session_id = create_session()
    response = _upload_and_index(client, session_id)
    assert response.status_code == 202
    request_id = response.headers["x-request-id"]
    assert len(request_id) == 8

    for stage in ("upload", "validate", "extract", "split", "embed_batch", "bm25_rebuild"):
        ends = _stage_ends(events, stage)
        assert ends, f"no stage_end for {stage}"
        for event in ends:
            assert event["request_id"] == request_id
            assert isinstance(event["duration_ms"], (int, float)) and event["duration_ms"] >= 0

    assert _stage_ends(events, "extract")[0]["pages"] == 1
    assert _stage_ends(events, "split")[0]["chunks"] >= 1
    batch = _stage_ends(events, "embed_batch")[0]
    assert batch["batch"] == 1 and batch["batches"] >= 1 and batch["chunks"] >= 1
    assert _stage_ends(events, "bm25_rebuild")[0]["chunks"] >= 1

    summaries = [event for event in events if event.get("event") == "request_summary"]
    assert summaries and summaries[0]["request_id"] == request_id
    assert summaries[0]["path"] == "/upload_pdf" and summaries[0]["status"] == 202
    jobs = [event for event in events if event.get("event") == "job_summary"]
    assert jobs and jobs[0]["request_id"] == request_id and jobs[0]["status"] == "ready"


def test_chat_logs_retrieval_and_generation_stages(client, fake_embeddings, fake_reranker, fake_llm, fake_rewrite_llm, events):
    session_id = create_session()
    _upload_and_index(client, session_id)
    events.clear()
    fake_rewrite_llm.reply = '{"standalone": "What is the penalty for section 15?", "is_comparison": false, "sub_queries": []}'
    response = client.post(
        "/chat",
        json={
            "session_id": session_id,
            "question": "and the penalty?",
            "history": [{"role": "user", "content": "Tell me about section 15"}],
        },
    )
    assert response.status_code == 200
    request_id = response.headers["x-request-id"]
    for stage in ("rewrite", "dense_search", "bm25_search", "rerank", "gate", "generate"):
        ends = _stage_ends(events, stage)
        assert ends, f"no stage_end for {stage}"
        assert all(event["request_id"] == request_id for event in ends)
    assert "hits" in _stage_ends(events, "dense_search")[0]
    assert "hits" in _stage_ends(events, "bm25_search")[0]
    assert "top_score" in _stage_ends(events, "rerank")[0]
    assert "passed" in _stage_ends(events, "gate")[0]
    assert _stage_ends(events, "generate")[0]["chunks"] >= 1
    summary = [event for event in events if event.get("event") == "request_summary"][-1]
    assert summary["status"] == 200 and "generate" in summary["stages"]


def test_failed_stage_is_named_with_reason(client, fake_embeddings, fake_reranker, fake_llm, events):
    session_id = create_session()
    _upload_and_index(client, session_id)
    events.clear()
    fake_llm.error = httpx.ReadTimeout("read timed out after 30s")
    response = client.post("/chat", json={"session_id": session_id, "question": "What is the penalty?", "history": []})
    assert response.status_code == 503
    errors = [event for event in events if event.get("event") == "stage_error"]
    assert errors and errors[0]["stage"] == "generate"
    assert errors[0]["error"] == "ReadTimeout"
    assert "timed out" in errors[0]["reason"]
    summary = [event for event in events if event.get("event") == "request_summary"][-1]
    assert summary["status"] == 503


def test_logs_never_contain_api_keys_or_document_text(client, fake_embeddings, fake_reranker, fake_llm, events):
    import logging

    fake_llm.error = RuntimeError("401 bad key test-key used at https://x/v1?key=AIzaSyA1234567890abcdefghijk")
    session_id = create_session()
    _upload_and_index(client, session_id)
    try:
        client.post("/chat", json={"session_id": session_id, "question": "penalty?", "history": []})
    except RuntimeError:
        pass
    lines = [str(event) for event in events]
    assert lines
    for line in lines:
        assert "test-key" not in line
        assert "AIzaSy" not in line
        assert SECRET_TEXT not in line
    assert logging.getLogger("rag.events").propagate is False


def test_upload_returns_202_with_extracting_before_background_extraction(client, fake_embeddings, monkeypatch):
    import backend.main as main

    in_handler = {"active": True, "extract_called_in_handler": False}
    original_extract = main.extract_pages

    def _spy_extract(*args, **kwargs):
        if in_handler["active"]:
            in_handler["extract_called_in_handler"] = True
        return original_extract(*args, **kwargs)

    monkeypatch.setattr(main, "extract_pages", _spy_extract)
    monkeypatch.setattr(main, "_ingest_pdf", lambda *args, **kwargs: None)

    session_id = create_session()
    response = _upload_and_index(client, session_id)
    in_handler["active"] = False
    assert response.status_code == 202
    assert in_handler["extract_called_in_handler"] is False
    doc = response.json()["docs"][0]
    assert doc["status"] == "extracting"
    status = client.get(f"/sessions/{session_id}").json()
    assert status["docs"][0]["status"] == "extracting"


def test_afc_log_line_is_silenced_and_dual_gemini_keys_warn(monkeypatch, caplog, events):
    import logging

    from backend import obs
    from backend.config import check_api_keys, get_settings

    obs.configure()
    afc_logger = logging.getLogger("google_genai.models")
    with caplog.at_level(logging.INFO):
        afc_logger.info("AFC is enabled with max remote calls: 10.")
    assert not any("AFC is enabled" in record.getMessage() for record in caplog.records)

    monkeypatch.setenv("GOOGLE_API_KEY", "key-one")
    monkeypatch.setenv("GEMINI_API_KEY", "key-two")
    get_settings.cache_clear()
    with caplog.at_level(logging.WARNING):
        warned = check_api_keys()
    assert warned is True
    assert any("GOOGLE_API_KEY" in record.getMessage() and "GEMINI_API_KEY" in record.getMessage() for record in caplog.records)
    assert any(event.get("event") == "config_warning" for event in events)
