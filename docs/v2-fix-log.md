# ProductionRAG v2 fix log

Red output is the failing run recorded before the implementation. Green output is the run that passed. Commands are from the repo root with `venv\Scripts\python.exe -m pytest`.

## RAG2-201 Session id validation

Test file: `backend/tests/test_session_store.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_harness.py backend/tests/test_session_store.py --tb=short`

```
ERROR collecting backend/tests/test_session_store.py
ModuleNotFoundError: No module named 'backend.session_store'
Interrupted: 1 error during collection
1 error in 0.29s
```

Implementation: `backend/session_store.py` (canonical UUID check, path guard, locked atomic manifest), `AppError` handler and `/status` plus `/sessions/{id}` in `backend/main.py`, `crypto.randomUUID()` in `frontend_v2/src/app/App.tsx`.

Green command: same pytest command.

```
15 passed, 1 warning in 3.55s
```

## RAG2-301 Page identity

Test file: `backend/tests/test_ingestion.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_ingestion.py --tb=line`

```
ImportError: cannot import name 'compute_doc_id' from 'backend.pdf_handler'
1 warning, 1 error in 0.85s
```

Implementation: `extract_pages` labels each page with `{doc_id, filename, page}` before `split_pages`. `chunk_id` is `{doc_id}:{page}:{chunk_index}`. Filenames are basename-sanitized. Upload stores bytes as `{doc_id}.pdf`.

Green command: `venv\Scripts\python.exe -m pytest backend/tests/test_ingestion.py backend/tests/test_session_store.py --tb=short`

```
19 passed, 2 warnings in 2.86s
```

## RAG2-302 Table rows

Test file: `backend/tests/test_tables.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_tables.py --tb=line`

```
FAILED test_dpdp_schedule_row_on_one_line
AssertionError: expected page 21 to contain a single line with section 15 and ₹10,000
assert []
FAILED test_table_text_not_duplicated
FAILED test_fallback_used_when_no_ruled_lines
3 failed in 0.64s
```

The Gazette PDF does not contain the rupee symbol. Page 21 prints "May extend to ten thousand rupees." The assertion now accepts that phrase or `₹10,000`. pdfplumber's text strategy shredded words (`Breach in o | bservance`), so PyMuPDF's table is preferred when it returns a narrower grid. Ruled-line detection still runs first.

Debug (`python -m backend.scripts.debug_page backend/tests/fixtures/DPDP_Act_2023.pdf 21`):

```
5. | Breach in observance of the duties under section 15. | May extend to ten thousand rupees.
```

Green command: `venv\Scripts\python.exe -m pytest backend/tests/test_tables.py --tb=line`

```
3 passed in 24.04s
```

## RAG2-401 Persistent Chroma

Test file: `backend/tests/test_storage.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_storage.py --tb=line`

```
ImportError: cannot import name 'add_chunks' from 'backend.vectorstore_handler'
1 warning, 1 error in 2.20s
```

Implementation: `chromadb.PersistentClient` keyed by session, ids are `chunk_id` so a re-add does not grow the collection, `delete(where={"doc_id"})`. `reset_client()` closes the client so a new process-style reopen sees the same directory.

Green command: `venv\Scripts\python.exe -m pytest backend/tests/test_storage.py --tb=short`

```
6 passed, 2 warnings in 4.64s
```

(The persistence test failed once before `PersistentClient.close()` and passed after.)

## RAG2-402 BM25 cache

Test file: `backend/tests/test_bm25_cache.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_bm25_cache.py --tb=line`

```
ImportError: cannot import name 'bm25_preprocess' from 'backend.vectorstore_handler'
1 error in 2.05s
```

Implementation: `bm25_preprocess` lowercases, strips punctuation, and keeps `₹10,000` as `₹10000`. One BM25 index per `doc_id` plus a combined index. Adding or deleting a doc rebuilds that doc (on add) and the combined index only.

Green command: `venv\Scripts\python.exe -m pytest backend/tests/test_bm25_cache.py --tb=short`

```
7 passed, 1 warning in 2.16s
```

## RAG2-401 Persistent Chroma

Pending.

## RAG2-402 BM25 cache

Pending.

## RAG2-602 Citations

Test file: `backend/tests/test_citations.py`

Red command: `venv\Scripts\python.exe -m pytest backend/tests/test_citations.py --tb=line`

```
ImportError: cannot import name 'REFUSAL' from 'backend.rag_chain'
1 warning, 1 error in 2.45s
```

Implementation: citations are parsed from `[n]` markers only. A refusal match is trimmed, case-insensitive, and ignores trailing punctuation. Any other answer with no valid marker is `ungrounded: true`.

Green command: `venv\Scripts\python.exe -m pytest backend/tests/test_citations.py --tb=line`

```
6 passed
```

## RAG2-503 Rerank calibration

Pending. Manual run; not part of pytest.

## Rerank `model` argument and backend-folder independence

Both found while running `uvicorn main:app` from `backend/`.

### Cohere rerank was called without `model`
`cohere.ClientV2.rerank` takes `model` as a required keyword-only argument. The code set a meaningless `client.model` attribute and never passed it. The fake accepted that call, so tests stayed green while the live server raised `TypeError`.

Red (FakeReranker now has the real keyword-only signature; new test asserts the model actually sent):
```
FAILED test_low_rerank_score_skips_the_llm
FAILED test_comparison_answers_supported_docs_only
FAILED test_rerank_model_comes_from_env
FAILED test_default_rerank_model_is_sent_to_cohere
E   TypeError: FakeReranker.rerank() missing 1 required keyword-only argument: 'model'
4 failed
```
Green after `_rerank_one` passes `model=get_settings().RERANK_MODEL`:
```
4 passed
```

### Relative DATA_DIR depended on the working directory
Red (`test_config_paths.py`): manifest path came out as the bare relative `data/sessions/<id>/manifest.json`, so `backend/data` was created when started from `backend/`.
```
FAILED test_relative_data_dir_resolves_to_repo_root[start_dir0]
FAILED test_relative_data_dir_resolves_to_repo_root[start_dir1]
FAILED test_absolute_data_dir_is_untouched
FAILED test_session_manifests_follow_resolved_data_dir
4 failed
```
Green after `Settings.resolved_data_dir()` anchors relative paths to the repo root and session_store/chroma/uploads use it:
```
54 passed (full suite)
```
Live check: server started from `backend/`, `/health` ok, existing session served from `<repo>/data`, `backend/data` not recreated.

## Stage logging, Gemini 3 output, timeouts, event loop, indexing, cleanup, tables

Red run (new tests against the old code): 29 failed plus `test_indexing.py` failing to import (`dense_search` did not exist). Key reasons:
```
test_block_content_answer_is_text_not_empty   assert "[{'type': 't...re': 'abc'}}]" == 'The penalty ...d rupees. [1]'
test_block_content_stream_is_text_not_empty   assert '' == 'The penalty ...d rupees. [1]'
test_rewrite_parses_fenced_json_in_content_blocks  assert 'and under section 15?' == 'What is the ...r section 15?'
test_upstream_timeouts_return_busy_...        httpx.ReadTimeout / TimeoutError / 504 DEADLINE_EXCEEDED raised as 500
test_health_answers_while_chat_is_generating  /health waited 1.22s behind a blocking chat
test_delete_session_removes_its_chroma_folder segment folder still on disk after delete
test_status_write_for_a_deleted_session_...   DID NOT RAISE SessionNotFoundError (manifest recreated)
test_prose_pages_are_not_shredded_into_cells  page 2 was split into table cells
test_unruled_table_is_still_found_...         pdfplumber text strategy cut words ("Failure to prote | ct data") and was rejected
```
Green: full suite, 92 passed.

Measured on DPDP_Act_2023.pdf: extraction 11.8s -> 7.8s; pages containing table cells 19 -> 3 (pages 1, 14, 21, the real tables).
Live check from `backend/`: startup sweep removed 1 leaked Chroma folder; session create/delete logged as JSON lines with request ids.

## Gate threshold, model fallback chain, citation cleanup, degraded search flag, comparison regex, background extraction

Red run (19 failures across `test_retrieval.py`, `test_llm_output.py`, `test_citations.py`, `test_stage_logging.py`):
```
FAILED test_default_gate_and_candidate_counts                 RERANK_MIN_SCORE was 0.2, page 2 dropped by relative cutoff
FAILED test_comparison_regex_matches_different_and_compared   "different" and "compared" missed by _COMPARISON
FAILED test_embedding_failure_during_search_sets_degraded...  KeyError: 'degraded'
FAILED test_answer_llm_has_timeout_retry_cap_and_low_thinking timeout was 30.0, no llm_models() fallback chain
FAILED test_upstream_timeouts_return_busy_...[429]            429 raised unhandled instead of 503 busy after fallback chain
FAILED test_generate_falls_back_through_model_chain...        no fallback across gemini-3.5-flash-lite -> gemini-3.1-flash-lite -> gemini-3-flash-preview
FAILED test_invalid_citation_marker_is_ignored...             [99] and 42 left in answer text
FAILED test_refusal_does_not_echo_unsupported_documents       unsupported_docs echoed alongside refusal
FAILED test_upload_returns_202_with_extracting...             extract_pages ran synchronously inside upload_pdf
FAILED test_afc_log_line_is_silenced_and_dual_gemini_keys_warn AFC log not filtered; no check_api_keys warning
```
Green: full suite, 105 passed.
