"""Build eval_results.json from pipeline outputs and RAGAS scores. Does not call a model."""

from __future__ import annotations

import collections
import datetime
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from backend.eval.paths import DATASET_PATH, RESULTS_DIR, result_path

REFUSAL = "I couldn't find that in the uploaded documents."
RAGAS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


def gold_pairs(item):
    return [(entry["file"], page) for entry in item["gold"] for page in entry["pages"]]


def hit_at(item, contexts, k, lenient=0):
    top = [(chunk["file"], chunk["page"]) for chunk in contexts[:k]]
    return all(
        any(filename == entry["file"] and any(abs(page - gold_page) <= lenient for gold_page in entry["pages"]) for filename, page in top)
        for entry in item["gold"]
    )


def first_rank(item, contexts):
    pairs = set(gold_pairs(item))
    for index, chunk in enumerate(contexts, 1):
        if (chunk["file"], chunk["page"]) in pairs:
            return index
    return None


def mean(values):
    values = [value for value in values if value is not None]
    return (round(sum(values) / len(values), 3), len(values)) if values else (None, 0)


def pct(values):
    values = [bool(value) for value in values]
    return (round(100 * sum(values) / len(values), 1), sum(values), len(values)) if values else (None, 0, 0)


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    index = min(len(values) - 1, max(0, int(round(p * (len(values) - 1)))))
    return values[index]


def main() -> None:
    tag = os.environ.get("TAG", "")
    outs_path = result_path("OUT_NAME", "pipeline_outputs.jsonl")
    scores_path = result_path("SCORE_NAME", "ragas_scores.jsonl")
    gold = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    outs = {
        json.loads(line)["id"]: json.loads(line)
        for line in outs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    scores = {}
    if scores_path.exists():
        scores = {
            json.loads(line)["id"]: json.loads(line)
            for line in scores_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    rows = []
    for item in gold:
        output = outs.get(item["id"])
        if not output or output.get("error"):
            rows.append(dict(id=item["id"], category=item["category"], error=(output or {}).get("error", "missing")))
            continue
        contexts = output["contexts"]
        row = dict(
            id=item["id"],
            category=item["category"],
            refused=output["refused"],
            exact_refusal=output["answer"].strip() == REFUSAL,
            gated=output["gated"],
            gen_model=output["gen_model"],
            rewrite_model=output["rewrite_model"],
            fallbacks=output["fallbacks"],
            total_ms=output["total_ms"],
            stage_ms=output["stage_ms"],
            n_ctx=len(contexts),
            unsupported=output["unsupported_docs"],
            ungrounded=output["ungrounded"],
            answer=output["answer"],
            standalone=output["standalone"],
            cited=[(source["filename"], source["page"]) for source in output["sources"]],
            retrieved=[(chunk["file"], chunk["page"]) for chunk in contexts],
        )
        if not item["should_refuse"]:
            row.update(
                hit1=hit_at(item, contexts, 1),
                hit3=hit_at(item, contexts, 3),
                hit_all=hit_at(item, contexts, len(contexts)) if contexts else False,
                rank=first_rank(item, contexts),
                page_recall=(
                    sum(1 for pair in set(gold_pairs(item)) if pair in set(row["retrieved"])) / len(set(gold_pairs(item)))
                ),
            )
            if not output["refused"]:
                pairs = set(gold_pairs(item))
                row["cite_hit"] = all(
                    any(filename == entry["file"] and page in entry["pages"] for filename, page in row["cited"])
                    for entry in item["gold"]
                )
                row["cite_hit_pm1"] = all(
                    any(filename == entry["file"] and any(abs(page - gold_page) <= 1 for gold_page in entry["pages"]) for filename, page in row["cited"])
                    for entry in item["gold"]
                )
                row["cite_precision"] = (sum(1 for cited in row["cited"] if cited in pairs) / len(row["cited"])) if row["cited"] else 0.0
        scored = scores.get(item["id"])
        if scored:
            row["ragas"] = scored["scores"]
            row["judge"] = scored["judge"]
            row["judge_errors"] = scored.get("errors", {})
        rows.append(row)

    ok = [row for row in rows if "error" not in row]
    answerable = [row for row in ok if row["category"] != "trap"]
    traps = [row for row in ok if row["category"] == "trap"]
    answered = [row for row in answerable if not row["refused"]]
    summary = dict(
        run_tag=tag,
        generated_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5, minutes=30))).strftime("%Y-%m-%d %H:%M IST"),
        n_total=len(gold),
        n_ok=len(ok),
        errors=[row for row in rows if "error" in row],
        ragas_answerable={metric: mean([row.get("ragas", {}).get(metric) for row in answerable]) for metric in RAGAS},
        ragas_answered_only={metric: mean([row.get("ragas", {}).get(metric) for row in answered]) for metric in RAGAS},
        retrieval=dict(
            hit_at_1=pct([row["hit1"] for row in answerable]),
            hit_at_3=pct([row["hit3"] for row in answerable]),
            hit_at_all_returned=pct([row["hit_all"] for row in answerable]),
            mrr=round(sum((1 / row["rank"]) if row["rank"] else 0 for row in answerable) / len(answerable), 3),
            gold_page_recall=mean([row["page_recall"] for row in answerable]),
        ),
        citations=dict(
            cite_hit=pct([row["cite_hit"] for row in answered]),
            cite_hit_pm1=pct([row["cite_hit_pm1"] for row in answered]),
            cite_precision=mean([row["cite_precision"] for row in answered]),
            ungrounded=sum(1 for row in answered if row["ungrounded"]),
        ),
        refusal=dict(
            trap_refusal_accuracy=pct([row["exact_refusal"] for row in traps]),
            false_refusal_rate=pct([row["refused"] for row in answerable]),
            traps_gated_before_llm=sum(1 for row in traps if row["gated"]),
        ),
        latency_ms=dict(
            total_median=quantile([row["total_ms"] for row in ok], 0.5),
            total_p90=quantile([row["total_ms"] for row in ok], 0.9),
            stages={
                stage: dict(
                    median=quantile([row["stage_ms"].get(stage) for row in ok if row["stage_ms"].get(stage) is not None], 0.5),
                    p90=quantile([row["stage_ms"].get(stage) for row in ok if row["stage_ms"].get(stage) is not None], 0.9),
                    n=sum(1 for row in ok if row["stage_ms"].get(stage) is not None),
                )
                for stage in ["rewrite", "dense_search", "bm25_search", "rerank", "gate", "generate"]
            },
        ),
        models=dict(
            generate=collections.Counter(row["gen_model"] or "none (gated)" for row in ok),
            rewrite=collections.Counter(row["rewrite_model"] or "none" for row in ok),
            fallback_events=sum(len(row["fallbacks"]) for row in ok),
        ),
        judges=collections.Counter(judge for row in ok for judge in (row.get("judge") or {}).values() if judge),
    )
    summary["by_category"] = {}
    for category in ["factual", "multi-page", "comparison", "follow-up", "trap"]:
        grouped = [row for row in ok if row["category"] == category]
        bucket = dict(n=len(grouped))
        if category == "trap":
            bucket["refusal_accuracy"] = pct([row["exact_refusal"] for row in grouped])
        else:
            bucket.update({metric: mean([row.get("ragas", {}).get(metric) for row in grouped])[0] for metric in RAGAS})
            bucket["hit_at_all"] = pct([row["hit_all"] for row in grouped])[0]
            bucket["hit_at_1"] = pct([row["hit1"] for row in grouped])[0]
            bucket["false_refusals"] = sum(1 for row in grouped if row["refused"])
            bucket["cite_hit"] = pct([row["cite_hit"] for row in grouped if not row["refused"]])[0]
        summary["by_category"][category] = bucket

    destination = RESULTS_DIR / f"eval_results{tag}.json"
    destination.write_text(json.dumps(dict(summary=summary, per_question=rows), indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
