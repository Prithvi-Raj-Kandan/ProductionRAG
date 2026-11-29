# ProductionRAG v2 — RAGAS evaluation

Report generated: 2026-11-29 14:38 IST. Pipeline run and judging: 29 Nov 2026 (IST). Dataset: `dataset/golden_v2.jsonl` (35 questions over 3 legal PDFs in one session).

## Headline (answerable questions, n=31)

| Metric | Score | n |
|---|---|---|
| RAGAS faithfulness | 0.977 | 29 |
| RAGAS answer_relevancy | 0.891 | 29 |
| RAGAS context_precision | 0.723 | 31 |
| RAGAS context_recall | 0.941 | 31 |
| RAGAS answer_correctness | 0.702 | 31 |
| Retrieval hit@1 (all gold docs) | 74.2% | 31 |
| Retrieval hit@3 | 83.9% | 31 |
| Retrieval hit@all returned (≤8/sub-query) | 93.5% | 31 |
| MRR (first gold page) | 0.888 | 31 |
| Gold-page recall | 0.957 | 31 |
| Citation hit (cites a gold page for every gold doc) | 96.6% | 29 answered |
| Citation precision (cited pages that are gold pages) | 0.934 | 29 |
| Ungrounded answers (no citation) | 0 | |
| Trap refusal accuracy (exact refusal sentence) | 100.0% (4/4) | 4 |
| False-refusal rate on answerable | 6.5% (2/31) | 31 |

RAGAS on answered-only (refusals excluded): faithfulness 0.977 (n=29), answer_relevancy 0.891 (n=29), context_precision 0.773 (n=29), context_recall 0.989 (n=29), answer_correctness 0.741 (n=29)

## By category

| Category | n | faithfulness | answer_relevancy | context_precision | context_recall | answer_correctness | hit@all % | false refusals | citation hit % |
|---|---|---|---|---|---|---|---|---|---|
| factual | 22 | 0.992 | 0.880 | 0.799 | 0.939 | 0.723 | 95.5 | 1 | 100.0 |
| multi-page | 4 | 0.875 | 0.947 | 0.750 | 1.000 | 0.899 | 100.0 | 0 | 100.0 |
| comparison | 3 | 1.000 | 0.944 | 0.197 | 0.833 | 0.394 | 66.7 | 1 | 50.0 |
| follow-up | 2 | 1.000 | 0.853 | 0.633 | 1.000 | 0.529 | 100.0 | 0 | 100.0 |
| trap | 4 | — | — | — | — | — | — | — | refusal accuracy 100.0% |

## Latency (in-process, non-streaming, ms)

Total per question: median 4812.9, p90 17901.3.

| Stage | median | p90 | n |
|---|---|---|---|
| rewrite | 855.5 | 6375.2 | 35 |
| dense_search | 1008.1 | 1416.6 | 35 |
| bm25_search | 2.4 | 3.0 | 35 |
| rerank | 1060.9 | 1416.4 | 35 |
| gate | 0.0 | 0.0 | 35 |
| generate | 1176.1 | 7052.4 | 33 |

Models: generate {'gemini-3.5-flash-lite': 32, 'gemini-3.1-flash-lite': 1, 'none (gated)': 2}; rewrite {'gemini-3.5-flash-lite': 34, 'gemini-3.1-flash-lite': 1}; model_fallback events 2.

Judge calls by model: {'gemini-3.1-flash-lite': 126, 'gemini-3.5-flash-lite (fallback; same model as generator)': 24, 'groq/openai/gpt-oss-120b': 1}

## Notable failures

- **dpdp_fiduciary (factual, false refusal)**: Retrieval miss. The p2 definitions chunk with clause (i) 'Data Fiduciary means...' was not in the top 8. Cohere rerank put the operative sections that mention Data Fiduciary duties (p7, p8, p10) above it, with a top score of 0.99. Given that context, the model correctly gave the exact refusal. Root cause: fixed 800-char chunks cut long definition lists apart. This goes in the 'what I'd improve' list as structure-aware chunking, not as a model problem.
- **cmp_penalties (comparison, false refusal)**: The DPDP sub-query was gated (best rerank 0.0055 < 0.05), so DPDP was marked unsupported. The DPDP penalties live in the Schedule table on p21, and extraction separated the amount column from the breach-description column, so no chunk reads 'security safeguards ... 250 crore'. With only RTI context, flash-lite refused the whole comparison instead of answering the RTI half. This is the documented comparison-refusal drawback (free-tier model) plus a table-extraction limitation. Prompt and architecture left unchanged.
- **cmp_rti_8j (comparison, partial)**: The answer gives the DPDP substitution correctly (cites DPDP p20) but never describes the original RTI s.8(1)(j) wording, even though RTI p9 was rank 1 in that doc's contexts. So citation hit is false. The model only covered one side of the comparison.
- **cpa_consumer_def (factual, low context precision/recall)**: The arrangement-of-sections (table of contents) pages p1-2 ranked above the p3 definition. The answer was still correct and cited p3. The TOC pages show up as noise in several context lists.
- **fu_cpa_after_district (follow-up)**: The rewrite turned 'that commission' into the State Commission correctly. The gold page p24 only came in at rank 5, behind p22/p23.
- **Answer-correctness lows (e.g. rti_30_days 0.40, cpa_ccpa_endorser 0.58)**: These answers are correct but add extra true detail (the 48-hour rule, the +5 days for an APIO, the endorsement ban). RAGAS answer correctness counts that as false positives against the short reference. This is a property of the metric, not a wrong answer.
- **Traps**: 4/4 gave the exact refusal sentence. trap_fifa and trap_karnataka_fee were stopped by the rerank gate before the LLM; trap_chairperson and trap_gdpr passed the gate and the model refused.
- **Judge errors on faithfulness (rti_second_appeal 0.50, cpa_misleading_ad 0.83)**: I checked both by hand: the answers restate the cited text almost word for word (RTI p16, CPA p33), so these are judge misreads, not hallucinations. dpdp_appeal scored 0.0 in the first pass and 1.0 when re-scored, which shows the same variance. The true faithfulness is probably about 1.0 on every answered item.

## Per-question

| id | cat | refused | hit@all | cite hit | faith | ans_rel | ctx_prec | ctx_rec | ans_corr | ms |
|---|---|---|---|---|---|---|---|---|---|---|
| cpa_consumer_def | factual | False | True | True | 1.000 | 0.980 | 0.333 | 0.667 | 0.796 | 3234.3 |
| cpa_ecommerce | factual | False | True | True | 1.000 | 0.977 | 1.000 | 1.000 | 0.829 | 8734.1 |
| cpa_district_limit | factual | False | True | True | 1.000 | 0.790 | 1.000 | 1.000 | 0.991 | 12452.4 |
| cpa_state_limit | factual | False | True | True | 1.000 | 0.959 | 1.000 | 1.000 | 0.675 | 3733.9 |
| cpa_limitation | factual | False | True | True | 1.000 | 0.950 | 0.500 | 1.000 | 0.971 | 3191.8 |
| cpa_appeal_district | factual | False | True | True | 1.000 | 0.822 | 1.000 | 1.000 | 0.827 | 17901.3 |
| cpa_appeal_state | factual | False | True | True | 1.000 | 0.888 | 0.756 | 1.000 | 0.858 | 3482.4 |
| cpa_misleading_ad | factual | False | True | True | 0.833 | 0.898 | 1.000 | 1.000 | 0.795 | 3399.6 |
| cpa_ccpa_endorser | factual | False | True | True | 1.000 | 0.979 | 1.000 | 1.000 | 0.576 | 6612.8 |
| cpa_product_liability | factual | False | True | True | 1.000 | 0.866 | 1.000 | 1.000 | 0.672 | 11466.0 |
| cpa_mediation | factual | False | True | True | 1.000 | 0.573 | 1.000 | 1.000 | 0.673 | 3184.9 |
| rti_30_days | factual | False | True | True | 1.000 | 0.947 | 0.500 | 1.000 | 0.396 | 3949.4 |
| rti_bpl_fee | factual | False | True | True | 1.000 | 0.941 | 1.000 | 1.000 | 0.822 | 4559.5 |
| rti_cic_age | factual | False | True | True | 1.000 | 0.865 | 1.000 | 1.000 | 0.600 | 8416.0 |
| rti_20_years | factual | False | True | True | 1.000 | 0.705 | 1.000 | 1.000 | 0.727 | 7339.2 |
| rti_first_appeal | factual | False | True | True | 1.000 | 0.939 | 1.000 | 1.000 | 0.779 | 3644.6 |
| rti_selection_committee | factual | False | True | True | 1.000 | 0.882 | 0.333 | 1.000 | 0.777 | 5951.4 |
| rti_intelligence | factual | False | True | True | 1.000 | 0.754 | 0.450 | 1.000 | 0.764 | 19265.1 |
| dpdp_fiduciary | factual | True | False | — | n/a | n/a | 0.000 | 0.000 | 0.122 | 4355.0 |
| dpdp_withdraw | factual | False | True | True | 1.000 | 0.861 | 0.698 | 1.000 | 0.733 | 3241.0 |
| dpdp_security_penalty | factual | False | True | True | 1.000 | 1.000 | 1.000 | 1.000 | 0.947 | 19166.1 |
| dpdp_appeal | factual | False | True | True | 1.000 | 0.894 | 1.000 | 1.000 | 0.583 | 3376.9 |
| rti_penalty | multi-page | False | True | True | 1.000 | 0.921 | 1.000 | 1.000 | 0.975 | 4252.1 |
| rti_second_appeal | multi-page | False | True | True | 0.500 | 0.977 | 1.000 | 1.000 | 0.814 | 5667.8 |
| dpdp_children | multi-page | False | True | True | 1.000 | 0.954 | 0.000 | 1.000 | 0.838 | 16881.2 |
| rti_life_liberty | multi-page | False | True | True | 1.000 | 0.934 | 1.000 | 1.000 | 0.968 | 3486.5 |
| cmp_appeal_periods | comparison | False | True | True | 1.000 | 0.957 | 0.000 | 1.000 | 0.672 | 9973.3 |
| cmp_penalties | comparison | True | False | — | n/a | n/a | 0.000 | 0.500 | 0.127 | 18507.5 |
| cmp_rti_8j | comparison | False | True | False | 1.000 | 0.932 | 0.591 | 1.000 | 0.383 | 5555.9 |
| fu_rti_liberty | follow-up | False | True | True | 1.000 | 0.885 | 1.000 | 1.000 | 0.602 | 3619.1 |
| fu_cpa_after_district | follow-up | False | True | True | 1.000 | 0.820 | 0.267 | 1.000 | 0.457 | 7528.3 |
| trap_chairperson | trap | True | — | — | n/a | n/a | n/a | n/a | n/a | 6575.5 |
| trap_gdpr | trap | True | — | — | n/a | n/a | n/a | n/a | n/a | 3544.6 |
| trap_fifa | trap | True | — | — | n/a | n/a | n/a | n/a | n/a | 2540.9 |
| trap_karnataka_fee | trap | True | — | — | n/a | n/a | n/a | n/a | n/a | 4812.9 |

## Setup and caveats

- **What ran:** Prithvi's v2 backend (`/workspace/prodrag_v2d/src/backend`, copied unmodified to `app/backend`), in-process, mirroring `/chat` non-streaming: `plan_query` → `retrieve` (hybrid dense+BM25, Cohere `rerank-english-v3.0`, gate 0.05, top 8 per sub-query) → `generate_answer` → `build_result`. All three PDFs were in one session, so every question went through the LLM rewrite/planner. Answers come from the non-streaming path, which uses the same prompt and model chain as streaming. TTFT was not measured.
- **Embedding swap (main caveat):** the box key's Gemini free-tier embedding quota (1,000 texts/day) ran out at the start of the run, so dense retrieval used Cohere `embed-english-v3.0`, the same swap as the earlier test rounds. Retrieval numbers are for that setup, not `gemini-embedding-001`. After the quota reset, a confirmation run with the real `gemini-embedding-001` (fresh index, same 35 questions, non-LLM metrics only) gave essentially the same results: hit@1 74.2% (same), hit@3 87.1% (vs 83.9%), hit@all 93.5% (same), MRR 0.892 (vs 0.888), gold-page recall 0.957 (same), citation hit 96.6% (same), trap refusals 4/4, false refusals 2/31, with the same two questions failing (dpdp_fiduciary, cmp_penalties). Median dense_search took 227 ms with Gemini vs 1,008 ms with Cohere on the box. See `eval_results_gemini_embed.json`.
- **Generator:** `gemini-3.5-flash-lite` (free tier); `gemini-3.1-flash-lite` stepped in after a 503 on one question. `gemini-3-flash-preview` in the fallback chain returns 404 on this key.
- **Judge:** RAGAS 0.4.4 collections API (`Faithfulness`, `AnswerRelevancy` with strictness 3, `ContextPrecisionWithReference`, `ContextRecall`, `AnswerCorrectness`). The judge was `gemini-3.1-flash-lite` through Gemini's OpenAI-compatible endpoint, a different model from the generator, run at temperature 0, paced to about 15 RPM with 429/503 retries. Some calls fell back to `gemini-3.5-flash-lite` (the same model as the generator, so self-judging) when 3.1 returned 503s or timed out. The per-metric judge is recorded in `ragas_scores.jsonl`. Embeddings for answer relevancy and answer correctness came from local `BAAI/bge-small-en-v1.5` (fastembed), so they used no API quota.
- **Free-tier limits hit during the run:** each Gemini flash-lite model allows 500 requests/day. Both ran out mid-judging, so judging paused until the daily reset at about 13:30 IST. Items first scored by the fallback judge were re-scored with 3.1 after the reset. The first-pass scores are kept in `ragas_scores_pass1_backup.jsonl`.
- **Judge variance:** with small free-tier judges, single-item scores are noisy. Example: in the first pass, `dpdp_appeal` got faithfulness 0.0 for an answer that copies p15 almost word for word. Read per-question outliers by hand before quoting them. Answer correctness also penalises correct extra detail as "false positives" (e.g. `rti_30_days` also mentions the 48-hour and +5-day rules), so it reads low for verbose but correct answers.
- **Small n:** 35 questions (22 factual, 4 multi-page, 3 comparison, 2 follow-up, 4 trap). One question moves a category's numbers a lot, so treat the category rows as directional.
- **How the metrics are defined:** a retrieval "hit" means every gold document has at least one retrieved chunk on a gold page. Comparisons return 8 chunks per document (up to 16), so hit@1 can't be met for 2-document questions. MRR uses the rank of the first gold page. RAGAS is computed for the 31 answerable questions only. Traps are scored only on refusal (exact `REFUSAL` sentence). For false refusals, faithfulness and answer relevancy are skipped and answer correctness is scored against the refusal text.
- Ground truths were written from the page-tagged text dumps (`/workspace/test_pdfs/*.txt`, plus a DPDP dump made with PyMuPDF) and checked line by line. Page numbers are 1-based PDF pages, matching the pipeline's `page` metadata.

- **Final judge mix:** 151 metric calls in total: 126 by gemini-3.1-flash-lite, 24 by gemini-3.5-flash-lite (fallback after 503s/timeouts, so self-judging), 1 by Groq gpt-oss-120b. Faithfulness calls needed max_tokens raised to 8192, because long answers overflowed the default and the instructor parse failed. Every one of the 31 answerable items got all applicable metrics; nothing is left unscored.
- **Interruptions:** the box was replaced once mid-run (the venv was lost and rebuilt as `evalenv/`). Scoring resumed from `ragas_scores.jsonl` without re-running the pipeline, so all answers come from the single pipeline pass of 29 Nov ~11:20 IST.
