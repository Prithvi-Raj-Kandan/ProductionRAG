"""Write backend/evaluation_results/evals_summary.md from the JSON report. Does not call a model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from backend.eval.paths import RESULTS_DIR


def main() -> None:
    data = json.loads((RESULTS_DIR / "eval_results.json").read_text(encoding="utf-8"))
    summary = data["summary"]
    per_question = data["per_question"]
    notes_path = RESULTS_DIR / "failure_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}

    def fmt(value):
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    lines = []
    lines.append("# ProductionRAG v2 — RAGAS evaluation\n")
    lines.append(
        f"Report generated: {summary['generated_at']}. Pipeline run and judging: 29 Nov 2026 (IST). "
        f"Dataset: `dataset/golden_v2.jsonl` ({summary['n_total']} questions over 3 legal PDFs in one session).\n"
    )
    lines.append("## Headline (answerable questions, n=31)\n")
    lines.append("| Metric | Score | n |\n|---|---|---|")
    for metric, (value, count) in summary["ragas_answerable"].items():
        lines.append(f"| RAGAS {metric} | {fmt(value)} | {count} |")
    retrieval = summary["retrieval"]
    citations = summary["citations"]
    refusal = summary["refusal"]
    lines.append(f"| Retrieval hit@1 (all gold docs) | {retrieval['hit_at_1'][0]}% | {retrieval['hit_at_1'][2]} |")
    lines.append(f"| Retrieval hit@3 | {retrieval['hit_at_3'][0]}% | {retrieval['hit_at_3'][2]} |")
    lines.append(
        f"| Retrieval hit@all returned (≤8/sub-query) | {retrieval['hit_at_all_returned'][0]}% | {retrieval['hit_at_all_returned'][2]} |"
    )
    lines.append(f"| MRR (first gold page) | {retrieval['mrr']} | {retrieval['hit_at_1'][2]} |")
    lines.append(f"| Gold-page recall | {fmt(retrieval['gold_page_recall'][0])} | {retrieval['gold_page_recall'][1]} |")
    lines.append(
        f"| Citation hit (cites a gold page for every gold doc) | {citations['cite_hit'][0]}% | {citations['cite_hit'][2]} answered |"
    )
    lines.append(
        f"| Citation precision (cited pages that are gold pages) | {fmt(citations['cite_precision'][0])} | {citations['cite_precision'][1]} |"
    )
    lines.append(f"| Ungrounded answers (no citation) | {citations['ungrounded']} | |")
    lines.append(
        f"| Trap refusal accuracy (exact refusal sentence) | {refusal['trap_refusal_accuracy'][0]}% "
        f"({refusal['trap_refusal_accuracy'][1]}/{refusal['trap_refusal_accuracy'][2]}) | 4 |"
    )
    lines.append(
        f"| False-refusal rate on answerable | {refusal['false_refusal_rate'][0]}% "
        f"({refusal['false_refusal_rate'][1]}/{refusal['false_refusal_rate'][2]}) | 31 |"
    )
    lines.append(
        "\nRAGAS on answered-only (refusals excluded): "
        + ", ".join(f"{metric} {fmt(value)} (n={count})" for metric, (value, count) in summary["ragas_answered_only"].items())
        + "\n"
    )
    lines.append("## By category\n")
    lines.append(
        "| Category | n | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness | hit@all % | false refusals | citation hit % |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    for category, values in summary["by_category"].items():
        if category == "trap":
            continue
        lines.append(
            f"| {category} | {values['n']} | {fmt(values['faithfulness'])} | {fmt(values['answer_relevancy'])} | "
            f"{fmt(values['context_precision'])} | {fmt(values['context_recall'])} | {fmt(values['answer_correctness'])} | "
            f"{values['hit_at_all']} | {values['false_refusals']} | {values['cite_hit']} |"
        )
    trap = summary["by_category"]["trap"]
    lines.append(
        f"| trap | {trap['n']} | — | — | — | — | — | — | — | refusal accuracy {trap['refusal_accuracy'][0]}% |\n"
    )
    lines.append("## Latency (in-process, non-streaming, ms)\n")
    latency = summary["latency_ms"]
    lines.append(f"Total per question: median {latency['total_median']}, p90 {latency['total_p90']}.\n")
    lines.append("| Stage | median | p90 | n |\n|---|---|---|---|")
    for stage, values in latency["stages"].items():
        lines.append(f"| {stage} | {values['median']} | {values['p90']} | {values['n']} |")
    lines.append(
        f"\nModels: generate {dict(summary['models']['generate'])}; rewrite {dict(summary['models']['rewrite'])}; "
        f"model_fallback events {summary['models']['fallback_events']}.\n"
    )
    lines.append(f"Judge calls by model: {dict(summary['judges'])}\n")
    lines.append("## Notable failures\n")
    for key, value in notes.items():
        lines.append(f"- **{key}**: {value}")
    lines.append("\n## Per-question\n")
    lines.append(
        "| id | cat | refused | hit@all | cite hit | faith | ans_rel | ctx_prec | ctx_rec | ans_corr | ms |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|"
    )
    for row in per_question:
        scores = row.get("ragas", {})
        lines.append(
            f"| {row['id']} | {row['category']} | {row.get('refused')} | {row.get('hit_all', '—')} | {row.get('cite_hit', '—')} | "
            f"{fmt(scores.get('faithfulness'))} | {fmt(scores.get('answer_relevancy'))} | {fmt(scores.get('context_precision'))} | "
            f"{fmt(scores.get('context_recall'))} | {fmt(scores.get('answer_correctness'))} | {row.get('total_ms')} |"
        )
    lines.append("\n## Setup and caveats\n")
    caveats = RESULTS_DIR / "caveats.md"
    lines.append(caveats.read_text(encoding="utf-8") if caveats.exists() else "")
    destination = RESULTS_DIR / "evals_summary.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", destination)


if __name__ == "__main__":
    main()
