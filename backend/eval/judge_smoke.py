"""Check that the Gemini and Groq judge endpoints accept one faithfulness call.

Reads GOOGLE_API_KEY (or GEMINI_API_KEY) and GROQ_API_KEY from the environment or the repo-root .env.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

from backend.eval.paths import load_env, require_env


async def main() -> None:
    load_env()
    gemini_key = require_env("GOOGLE_API_KEY", "GEMINI_API_KEY")
    groq_key = require_env("GROQ_API_KEY")
    targets = [
        ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", gemini_key, "gemini-3.1-flash-lite"),
        ("groq", "https://api.groq.com/openai/v1", groq_key, "openai/gpt-oss-120b"),
    ]
    for name, base, key_env, model in targets:
        client = AsyncOpenAI(base_url=base, api_key=os.environ[key_env], max_retries=3)
        llm = llm_factory(model, client=client, temperature=0)
        metric = Faithfulness(llm=llm)
        started = time.time()
        try:
            result = await metric.ascore(
                user_input="What is the capital of France?",
                response="Paris is the capital of France [1].",
                retrieved_contexts=["Paris is the capital and largest city of France."],
            )
            print(name, "ok", result.value, round(time.time() - started, 1))
        except Exception as exc:
            print(name, "err", type(exc).__name__, str(exc)[:300])


if __name__ == "__main__":
    asyncio.run(main())
