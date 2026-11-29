# RAGAS harness

Golden-set evaluation for the v2 pipeline. Phase 1 runs each question in-process through the same path as `/chat` (`plan_query` → `retrieve` → `generate_answer` → `build_result`). Phase 2 scores those outputs with RAGAS 0.4.4. The report step only reads files.

The 29 Nov 2026 run is in [`../evaluation_results/evals_summary.md`](../evaluation_results/evals_summary.md). That scored run used Cohere `embed-english-v3.0` for dense retrieval because the Gemini free-tier embed quota (1,000 texts/day) was exhausted. A later pass with `gemini-embedding-001` confirmed retrieval: hit@3 87.1% versus 83.9% on the Cohere index. Judges were `gemini-3.1-flash-lite`, then `gemini-3.5-flash-lite`, then Groq `openai/gpt-oss-120b` (151 calls: 126, 24, and 1).

Nothing else imported the old `backend/eval.py` (a 20-question synthesized test set). This package replaces it.

## Setup

From the repo root:

```bash
pip install -r requirements-eval.txt
```

Put keys in the repo-root `.env` or the environment. The scripts do not read keys from anywhere else and do not write them.

| Variable | Used for |
| --- | --- |
| `GOOGLE_API_KEY` | Generation, and dense embeddings when `EVAL_EMBED=gemini`. The judge uses this too. |
| `GEMINI_API_KEY` | Judge only, and only when `GOOGLE_API_KEY` is unset. The pipeline's embedder still requires `GOOGLE_API_KEY`. |
| `COHERE_API_KEY` | Rerank, and dense embeddings when `EVAL_EMBED=cohere` (the default). |
| `GROQ_API_KEY` | Last judge in the chain. |
| `EVAL_PDF_DIR` | Directory holding `Consumer_Protection_Act_2019.pdf`, `RTI_Act_2005.pdf`, and `DPDP_Act_2023.pdf`. |

Scratch indexes, uploads, and the session id go to `data/eval/<cohere|gemini>/`. That tree is gitignored. Do not commit `.env`, key files, or vector-store data.

## Phase 1 — pipeline

```bash
EVAL_PDF_DIR=/path/to/pdfs python backend/eval/run_pipeline.py
```

`EVAL_EMBED=cohere` (default) swaps only the dense embedder to Cohere `embed-english-v3.0`. `EVAL_EMBED=gemini` uses `gemini-embedding-001`. Outputs append to `backend/evaluation_results/pipeline_outputs.jsonl`. Ids already in that file are skipped, so a rerun resumes. Point a fresh file at `OUT_NAME`:

```bash
EVAL_EMBED=gemini OUT_NAME=pipeline_outputs_gemini_embed.jsonl \
  EVAL_PDF_DIR=/path/to/pdfs python backend/eval/run_pipeline.py
```

`GAP_S` (default 9) is the pause between questions.

## Phase 2 — RAGAS

```bash
python backend/eval/score_ragas.py
```

Scores faithfulness, answer relevancy, context precision, context recall, and answer correctness for the 31 answerable questions. Traps are not sent to the judge. The judge chain is:

1. `gemini-3.1-flash-lite` (4s gap, about 15 RPM)
2. `gemini-3.5-flash-lite` (4s gap; same family as the generator, so a fallback is self-judging)
3. Groq `openai/gpt-oss-120b` (6s gap)

A failed call, including HTTP 429, falls through to the next judge. The judge that scored each metric is stored on the row. Answer relevancy and answer correctness use local `BAAI/bge-small-en-v1.5` (fastembed), so those embeddings do not spend API quota. Rows append to `backend/evaluation_results/ragas_scores.jsonl` and finished ids are skipped. `SCORE_NAME` and `OUT_NAME` override those filenames. `CONC` (default 2) is the in-flight item cap; the pacer still serializes HTTP calls.

`python backend/eval/judge_smoke.py` sends one faithfulness item to Gemini and to Groq.

## Report

```bash
python backend/eval/report.py
python backend/eval/write_md.py
```

`report.py` writes `backend/evaluation_results/eval_results.json` (or `eval_results${TAG}.json`). `write_md.py` writes `evals_summary.md` next to it, including `caveats.md` and `failure_notes.json`. Neither script calls a model. Re-running `report.py` refreshes `generated_at` from the clock; it does not rescore.

Rebuild the question file in place with `python backend/eval/dataset/build_dataset.py`.

## Free-tier time

A full phase 1 is 35 questions at `GAP_S=9`, plus upload and embed time. Cohere embed calls are batches of 96 with up to six tries and a 15s sleep on a 429. Gemini's free embed quota is 1,000 texts/day; when it is gone, use `EVAL_EMBED=cohere`.

Phase 2 is about 151 metric calls. Each Gemini flash-lite model allows about 500 requests/day on the free tier, and both models ran out during the recorded judging. That run waited for the daily reset at about 13:30 IST, then resumed from `ragas_scores.jsonl` without re-running the pipeline. Budget for that pause. This harness is not a CI step.
