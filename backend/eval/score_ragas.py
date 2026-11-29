"""Phase 2: RAGAS scoring of pipeline outputs with a free-tier judge chain.

Order: gemini-3.1-flash-lite, then gemini-3.5-flash-lite, then Groq openai/gpt-oss-120b.
Calls are paced, 429s fall through to the next judge, and each item is saved before the next one starts.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import warnings
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
warnings.filterwarnings("ignore")

import httpx
from fastembed import TextEmbedding
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from backend.eval.paths import DATASET_PATH, load_env, require_env, result_path

REFUSAL = "I couldn't find that in the uploaded documents."
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE = "https://api.groq.com/openai/v1"


class Pacer:
    def __init__(self, gap):
        self.gap, self.last, self.lock = gap, 0.0, asyncio.Lock()

    async def __call__(self, request):
        async with self.lock:
            wait = self.last + self.gap - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            self.last = time.monotonic()


def make_llm(base, key_env, model, gap):
    async def log_resp(resp):
        if resp.status_code != 200:
            print(f"   http {resp.status_code} {model} retry-after={resp.headers.get('retry-after')}", flush=True)

    client = httpx.AsyncClient(
        timeout=httpx.Timeout(45.0, connect=10.0),
        event_hooks={"request": [Pacer(gap)], "response": [log_resp]},
    )
    openai_client = AsyncOpenAI(
        base_url=base,
        api_key=os.environ[key_env],
        max_retries=1,
        timeout=40.0,
        http_client=client,
    )
    return llm_factory(model, client=openai_client, temperature=0, max_tokens=8192)


class LocalEmb(BaseRagasEmbedding):
    def __init__(self):
        super().__init__()
        self.m = TextEmbedding("BAAI/bge-small-en-v1.5")

    def embed_text(self, text, **kwargs):
        return list(map(float, next(iter(self.m.embed([text])))))

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)

    def embed_texts(self, texts, **kwargs):
        return [list(map(float, vector)) for vector in self.m.embed(list(texts))]

    async def aembed_texts(self, texts, **kwargs):
        return self.embed_texts(texts)


def metrics_for(llm, embeddings):
    return dict(
        faithfulness=Faithfulness(llm=llm),
        answer_relevancy=AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=3),
        context_precision=ContextPrecisionWithReference(llm=llm),
        context_recall=ContextRecall(llm=llm),
        answer_correctness=AnswerCorrectness(llm=llm, embeddings=embeddings),
    )


def build_judges():
    # 3.1-flash-lite hit its 500/day free quota mid-run; remaining items were judged by the fallbacks.
    gemini_key = require_env("GOOGLE_API_KEY", "GEMINI_API_KEY")
    groq_key = require_env("GROQ_API_KEY")
    judges = [
        ("gemini-3.1-flash-lite", make_llm(GEMINI_BASE, gemini_key, "gemini-3.1-flash-lite", 4.0)),
        (
            "gemini-3.5-flash-lite (fallback; same model as generator)",
            make_llm(GEMINI_BASE, gemini_key, "gemini-3.5-flash-lite", 4.0),
        ),
        ("groq/openai/gpt-oss-120b", make_llm(GROQ_BASE, groq_key, "openai/gpt-oss-120b", 6.0)),
    ]
    embeddings = LocalEmb()
    return [(name, metrics_for(llm, embeddings)) for name, llm in judges]


async def main():
    load_env()
    judge_chain = build_judges()
    outs_path = result_path("OUT_NAME", "pipeline_outputs.jsonl")
    scores_path = result_path("SCORE_NAME", "ragas_scores.jsonl")
    gold = {
        json.loads(line)["id"]: json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    outs = [json.loads(line) for line in outs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    done = {}
    if scores_path.exists():
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row
    sem = asyncio.Semaphore(int(os.environ.get("CONC", "2")))

    async def score_one(metric, kwargs):
        last = None
        for judge_name, metrics in judge_chain:
            try:
                result = await metrics[metric].ascore(**kwargs)
                return float(result.value), judge_name, None
            except Exception as exc:
                last = f"{judge_name}: {type(exc).__name__}: {str(exc)[:160]}"
                print("   judge fail", metric, last, flush=True)
        return None, None, last

    async def one(output):
        item = gold[output["id"]]
        if item["should_refuse"] or output["id"] in done or output.get("error"):
            return
        async with sem:
            question = output.get("standalone") or item["question"]
            contexts = [chunk["text"] for chunk in output["contexts"]]
            record = dict(id=output["id"], category=item["category"], judged_question=question, scores={}, judge={}, errors={})
            plan = []
            if contexts:
                plan += [
                    ("context_precision", dict(user_input=question, reference=item["ground_truth"], retrieved_contexts=contexts)),
                    ("context_recall", dict(user_input=question, reference=item["ground_truth"], retrieved_contexts=contexts)),
                ]
            else:
                record["scores"].update(context_precision=0.0, context_recall=0.0)
                record["judge"].update(
                    context_precision="n/a (gated, no contexts)",
                    context_recall="n/a (gated, no contexts)",
                )
            plan.append(("answer_correctness", dict(user_input=question, response=output["answer"], reference=item["ground_truth"])))
            if not output["refused"] and contexts:
                plan += [
                    ("faithfulness", dict(user_input=question, response=output["answer"], retrieved_contexts=contexts)),
                    ("answer_relevancy", dict(user_input=question, response=output["answer"])),
                ]
            for metric, kwargs in plan:
                print("  start", output["id"], metric, flush=True)
                value, judge, err = await score_one(metric, kwargs)
                record["scores"][metric] = value
                record["judge"][metric] = judge
                if err:
                    record["errors"][metric] = err
            with scores_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(
                "DONE",
                output["id"],
                {key: (round(value, 3) if value is not None else None) for key, value in record["scores"].items()},
                flush=True,
            )

    await asyncio.gather(*(one(output) for output in outs))


if __name__ == "__main__":
    asyncio.run(main())
