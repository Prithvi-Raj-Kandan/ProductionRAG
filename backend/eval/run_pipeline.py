"""Phase 1: run every golden question through the unmodified v2 pipeline, in-process.

Mirrors /chat: plan_query -> retrieve (hybrid + Cohere rerank + gate) -> generate_answer -> build_result.
Keys come from the environment or the repo-root .env and are not written to disk.

EVAL_EMBED=cohere (default) swaps dense embeddings to Cohere embed-english-v3.0.
EVAL_EMBED=gemini uses the pipeline's gemini-embedding-001.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from backend.eval.paths import (  # noqa: E402
    DATASET_PATH,
    embed_backend,
    load_env,
    require_env,
    result_path,
    scratch_data_dir,
)

PDF_NAMES = [
    "Consumer_Protection_Act_2019.pdf",
    "RTI_Act_2005.pdf",
    "DPDP_Act_2023.pdf",
]


def pdf_paths() -> list[str]:
    directory = os.environ.get("EVAL_PDF_DIR", "").strip()
    if not directory:
        names = ", ".join(PDF_NAMES)
        raise SystemExit(f"Set EVAL_PDF_DIR to a directory containing {names}.")
    paths = [os.path.join(directory, name) for name in PDF_NAMES]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise SystemExit("Missing PDFs:\n" + "\n".join(missing))
    return paths


def _use_cohere_embeddings() -> None:
    """Dense embeddings only. Retrieval, rerank, and generation stay on the v2 path."""
    import cohere

    import backend.config as cfg
    import backend.vectorstore_handler as vh

    require_env("COHERE_API_KEY")

    class CohereEmbeddings:
        def __init__(self) -> None:
            self.c = cohere.ClientV2(api_key=os.environ["COHERE_API_KEY"])

        def _e(self, texts, input_type):
            out = []
            for i in range(0, len(texts), 96):
                for attempt in range(6):
                    try:
                        response = self.c.embed(
                            model="embed-english-v3.0",
                            texts=texts[i : i + 96],
                            input_type=input_type,
                            embedding_types=["float"],
                        )
                        break
                    except Exception as exc:
                        if "429" in str(exc) and attempt < 5:
                            time.sleep(15)
                            continue
                        raise
                out += [list(map(float, vector)) for vector in response.embeddings.float_]
            return out

        def embed_documents(self, texts):
            return self._e(texts, "search_document")

        def embed_query(self, query):
            return self._e([query], "search_query")[0]

    # Collection metadata records the model that built the index.
    cfg.get_settings().EMBEDDING_MODEL = "cohere-embed-english-v3.0(eval-harness)"
    embeddings = CohereEmbeddings()
    vh.get_embedding_model = lambda: embeddings


def _capture_events() -> list:
    events: list = []

    class Capture(logging.Handler):
        def emit(self, record):
            try:
                events.append(json.loads(record.getMessage()))
            except Exception:
                pass

    logger = logging.getLogger("rag.events")
    logger.handlers = [Capture()]
    logger.propagate = False
    return events


def main() -> None:
    load_env()
    embed = embed_backend()
    scratch = scratch_data_dir(embed)
    # Isolate this run from the app's data dir before settings are cached.
    os.environ["DATA_DIR"] = str(scratch)
    os.environ["CHROMA_DIR"] = str(scratch / "chroma")
    os.environ["UPLOAD_DIR"] = str(scratch / "uploads")

    from fastapi.testclient import TestClient

    import backend.main as mm
    from backend import obs
    from backend.errors import AppError
    from backend.rag_chain import REFUSAL, build_result, generate_answer, is_refusal
    from backend.retrieval import plan_query, retrieve
    from backend.session_store import get_status, ready_doc_ids

    if embed == "cohere":
        _use_cohere_embeddings()
    else:
        require_env("GOOGLE_API_KEY")

    events = _capture_events()
    out_path = result_path("OUT_NAME", "pipeline_outputs.jsonl")
    gap_s = float(os.environ.get("GAP_S", "9"))
    pdfs = pdf_paths()

    client = TestClient(mm.app)
    sid_file = scratch / "session_id.txt"
    sid = sid_file.read_text(encoding="utf-8").strip() if sid_file.exists() else None
    if not sid or not get_status(sid)["ready"]:
        sid = client.post("/sessions").json()["session_id"]
        sid_file.write_text(sid, encoding="utf-8")
        for path in pdfs:
            started = time.perf_counter()
            with open(path, "rb") as handle:
                payload = handle.read()
            response = client.post(
                "/upload_pdf",
                data={"session_id": sid},
                files=[("files", (os.path.basename(path), payload, "application/pdf"))],
            )
            print(
                "upload",
                os.path.basename(path),
                response.status_code,
                round(time.perf_counter() - started, 1),
                "s",
                flush=True,
            )
        print(json.dumps(client.get("/status", params={"session_id": sid}).json()), flush=True)

    status = get_status(sid)
    ready = ready_doc_ids(sid)
    ready_docs = [
        {"doc_id": doc_id, "filename": doc.get("filename", "")}
        for doc_id, doc in status["docs"].items()
        if doc.get("status") == "ready"
    ]
    names = {doc["doc_id"]: doc["filename"] for doc in ready_docs}
    assert len(ready_docs) == 3, status

    done: set[str] = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    for row in rows:
        if row["id"] in done:
            continue
        err = None
        plan = found = raw = payload = None
        attempt = 0
        for attempt in range(4):
            events.clear()
            request_id = obs.start_request()
            started = time.perf_counter()
            err = None
            try:
                plan = plan_query(row["question"], row["history"], ready_docs)
                found = retrieve(sid, plan, ready, names)
                if found.gated:
                    raw = REFUSAL
                    payload = build_result(REFUSAL, [], [], [], sid, degraded=found.degraded)
                else:
                    raw = generate_answer(plan.standalone, found.chunks, found.unsupported_docs)
                    payload = build_result(
                        raw, found.chunks, [], found.unsupported_docs, sid, degraded=found.degraded
                    )
                break
            except AppError as exc:
                err = f"{type(exc).__name__}:{exc.code}"
                print("  retry", row["id"], err, flush=True)
                time.sleep(35 * (attempt + 1))
        total_ms = round((time.perf_counter() - started) * 1000, 1)
        if err and attempt == 3:
            record = dict(id=row["id"], error=err)
        else:
            captured = list(events)
            generated = [event for event in captured if event.get("event") == "stage_end" and event.get("stage") == "generate"]
            rewritten = [event for event in captured if event.get("event") == "stage_end" and event.get("stage") == "rewrite"]
            record = dict(
                id=row["id"],
                request_id=request_id,
                run_at=datetime.datetime.now().isoformat(timespec="seconds"),
                standalone=plan.standalone,
                is_comparison=plan.is_comparison,
                sub_queries=len(plan.sub_queries),
                gated=found.gated,
                best_score=round(found.best_score, 4),
                degraded=found.degraded,
                unsupported_docs=found.unsupported_docs,
                contexts=[
                    dict(
                        file=doc.metadata.get("filename"),
                        page=doc.metadata.get("page"),
                        chunk_id=doc.metadata.get("chunk_id"),
                        text=doc.page_content,
                    )
                    for doc in found.chunks
                ],
                raw_answer=raw,
                answer=payload["answer"],
                sources=payload["sources"],
                ungrounded=payload["ungrounded"],
                refused=is_refusal(payload["answer"]),
                gen_model=(generated[0].get("model") if generated else None),
                rewrite_model=(rewritten[0].get("model") if rewritten else None),
                fallbacks=[
                    (event.get("stage"), event.get("model"), event.get("next_model"))
                    for event in captured
                    if event.get("event") == "model_fallback"
                ],
                rewrite_fallback=any(event.get("event") == "rewrite_fallback" for event in captured),
                rerank=[
                    dict(sub=event.get("sub_query"), top=event.get("top"), top_score=event.get("top_score"))
                    for event in captured
                    if event.get("event") == "stage_end" and event.get("stage") == "rerank"
                ],
                stage_ms=obs.stage_totals(),
                total_ms=total_ms,
                retries=attempt,
            )
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        preview = (record.get("answer") or record.get("error", ""))[:110].replace("\n", " ")
        print(
            row["id"],
            "| refused" if record.get("refused") else "|",
            record.get("gen_model"),
            record.get("total_ms"),
            "|",
            preview,
            flush=True,
        )
        time.sleep(gap_s)


if __name__ == "__main__":
    main()
