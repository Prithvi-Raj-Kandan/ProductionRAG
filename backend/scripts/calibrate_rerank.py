"""Score the calibration questions and refuse to pick a threshold that does not separate them.

This calls the real embedding and Cohere APIs. It does not write RERANK_MIN_SCORE.
Usage: python -m backend.scripts.calibrate_rerank path/to/DPDP_Act_2023.pdf [--model rerank-multilingual-v3.0]
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

# Works from the repo root, from backend/, or as `python -m backend.scripts.calibrate_rerank`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.config import get_settings  # noqa: E402
from backend.pdf_handler import compute_doc_id, extract_pages, split_pages
from backend.retrieval import QueryPlan, retrieve
from backend.vectorstore_handler import add_chunks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate RERANK_MIN_SCORE on the DPDP Act.")
    parser.add_argument("pdf")
    parser.add_argument("--model", default="")
    parser.add_argument("--questions", default=str(Path(__file__).with_name("calibration_questions.json")))
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.model:
        settings.RERANK_MODEL = args.model
    # Score every candidate. The gate is disabled for this run by using a zero threshold.
    settings.RERANK_MIN_SCORE = 0.0

    data = Path(args.pdf).read_bytes()
    doc_id = compute_doc_id(data)
    chunks = split_pages(extract_pages(data, doc_id, Path(args.pdf).name))
    session_id = str(uuid.uuid4())
    add_chunks(session_id, chunks)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    rows = []
    for item in questions:
        plan = QueryPlan(standalone=item["question"], sub_queries=[{"doc_id": doc_id, "query": item["question"]}])
        found = retrieve(session_id, plan, [doc_id], {doc_id: Path(args.pdf).name})
        top_page = found.chunks[0].metadata.get("page") if found.chunks else None
        rows.append({
            "label": item["label"],
            "question": item["question"],
            "best_score": round(found.best_score, 4),
            "top_page": top_page,
            "expected_page": item.get("expected_page"),
        })

    answerable = [row["best_score"] for row in rows if row["label"] == "answerable"]
    traps = [row["best_score"] for row in rows if row["label"] == "trap"]
    low_answerable = min(answerable) if answerable else 0.0
    high_trap = max(traps) if traps else 1.0
    print(f"{'label':<12} {'best':>8} {'page':>6} question")
    for row in rows:
        print(f"{row['label']:<12} {row['best_score']:>8.4f} {str(row['top_page']):>6} {row['question']}")
    print(f"\nlowest answerable={low_answerable:.4f} highest trap={high_trap:.4f}")
    if low_answerable <= high_trap:
        print("OVERLAP: do not set RERANK_MIN_SCORE. A halfway threshold would refuse a real question or let a trap through.")
        print("Try --model rerank-multilingual-v3.0, rephrase a weak question, or check whether its expected page was retrieved.")
        return 2
    suggested = (low_answerable + high_trap) / 2
    print(f"Groups separate. Suggested RERANK_MIN_SCORE={suggested:.4f}. Approve this table before changing the default.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
