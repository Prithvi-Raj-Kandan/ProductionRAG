"""Rewrite, hybrid search, rerank, and the confidence gate."""

from __future__ import annotations

import contextvars
import json
import logging
import re
from dataclasses import dataclass, field

from backend.config import get_settings
from backend.errors import RateLimitedError, UpstreamOverloadedError, is_overloaded, is_rate_limited
from backend.obs import emit, redact, short_id, stage
from backend.rag_chain import get_rewrite_llm, invoke_for_model, message_text
from backend.vectorstore_handler import dense_search, get_bm25

logger = logging.getLogger(__name__)

_COMPARISON = re.compile(
    r"\b(differ|differs|different|difference|differences|compare|compares|compared|comparing|comparison|comparisons|versus|vs\.?)\b",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_dense_degraded: contextvars.ContextVar[bool] = contextvars.ContextVar("dense_degraded", default=False)


@dataclass
class QueryPlan:
    standalone: str
    is_comparison: bool = False
    sub_queries: list[dict] = field(default_factory=list)


@dataclass
class RetrievalResult:
    chunks: list
    best_score: float
    gated: bool
    unsupported_docs: list[str] = field(default_factory=list)
    degraded: bool = False


def get_reranker():
    settings = get_settings()
    import cohere

    return cohere.ClientV2(api_key=settings.COHERE_API_KEY or "missing")


def plan_query(question: str, history: list[dict], ready_docs: list[dict]) -> QueryPlan:
    """Turn follow-ups into one standalone question, and comparisons into one query per doc."""
    docs = [doc for doc in ready_docs if doc.get("doc_id")]
    if not history and len(docs) <= 1:
        only = docs[0]["doc_id"] if docs else None
        sub = [{"doc_id": only, "query": question}] if only else []
        return QueryPlan(standalone=question, is_comparison=False, sub_queries=sub)
    try:
        with stage("rewrite", history_turns=len(history), docs=len(docs)) as info:
            planned, model_used = _plan_with_llm(question, history, docs)
            info.update(
                model=model_used,
                is_comparison=planned.is_comparison,
                sub_queries=len(planned.sub_queries),
            )
    except Exception as exc:
        if is_overloaded(exc):
            raise UpstreamOverloadedError() from exc
        emit("rewrite_fallback", reason=redact(str(exc)))
        planned = None
    if planned is None:
        planned = _plan_heuristic(question, docs)
    known = {doc["doc_id"] for doc in docs}
    planned.sub_queries = [item for item in planned.sub_queries if item.get("doc_id") in known]
    if planned.is_comparison and not planned.sub_queries:
        planned.sub_queries = [{"doc_id": doc["doc_id"], "query": planned.standalone} for doc in docs]
    return planned


def retrieve(
    session_id: str,
    plan: QueryPlan,
    allowed_doc_ids: list[str],
    names: dict[str, str] | None = None,
) -> RetrievalResult:
    names = names or {}
    _dense_degraded.set(False)
    if plan.is_comparison and plan.sub_queries:
        kept = []
        unsupported = []
        best_scores = []
        for index, sub in enumerate(plan.sub_queries):
            doc_id = sub["doc_id"]
            hits = _rerank_one(session_id, sub["query"], doc_id=doc_id, allowed_doc_ids=[doc_id], sub_index=index)
            best = hits[0][0] if hits else 0.0
            best_scores.append(best)
            if not _gate(best, sub_query=index, doc_id=doc_id):
                unsupported.append(names.get(doc_id, doc_id))
                continue
            kept.extend(_select(hits))
        degraded = _dense_degraded.get()
        if not kept:
            return RetrievalResult(chunks=[], best_score=max(best_scores, default=0.0), gated=True, degraded=degraded)
        return RetrievalResult(
            chunks=_dedupe(kept),
            best_score=max(best_scores, default=0.0),
            gated=False,
            unsupported_docs=unsupported,
            degraded=degraded,
        )
    hits = _rerank_one(session_id, plan.standalone, allowed_doc_ids=allowed_doc_ids, sub_index=0)
    best = hits[0][0] if hits else 0.0
    degraded = _dense_degraded.get()
    if not _gate(best, sub_query=0):
        return RetrievalResult(chunks=[], best_score=best, gated=True, degraded=degraded)
    return RetrievalResult(chunks=_select(hits), best_score=best, gated=False, degraded=degraded)


def _gate(best: float, sub_query: int, doc_id: str | None = None) -> bool:
    threshold = get_settings().RERANK_MIN_SCORE
    with stage("gate", sub_query=sub_query, doc_id=short_id(doc_id), best_score=round(best, 4), threshold=threshold) as info:
        passed = best >= threshold
        info["passed"] = passed
    return passed


def _plan_with_llm(question: str, history: list[dict], docs: list[dict]) -> tuple[QueryPlan, str]:
    settings = get_settings()
    turns = history[-settings.HISTORY_TURNS :]
    catalog = "\n".join(f"{doc['doc_id']}: {doc.get('filename', '')}" for doc in docs)
    history_text = "\n".join(f"{turn.get('role', 'user')}: {turn.get('content', '')}" for turn in turns)
    prompt = (
        "Rewrite the latest user question into one standalone question using the history. "
        "If it compares documents, set is_comparison true and write one query per relevant doc_id. "
        "Reply with JSON only: {\"standalone\": str, \"is_comparison\": bool, "
        "\"sub_queries\": [{\"doc_id\": str, \"query\": str}]}.\n"
        f"Documents:\n{catalog}\nHistory:\n{history_text}\nQuestion: {question}"
    )
    models = settings.rewrite_models()
    last_exc: Exception | None = None
    for index, model in enumerate(models):
        try:
            reply = invoke_for_model(get_rewrite_llm, model).invoke(prompt)
            data = parse_json_reply(message_text(reply))
            return (
                QueryPlan(
                    standalone=str(data.get("standalone") or question),
                    is_comparison=bool(data.get("is_comparison")),
                    sub_queries=list(data.get("sub_queries") or []),
                ),
                model,
            )
        except Exception as exc:
            last_exc = exc
            if is_overloaded(exc) and index + 1 < len(models):
                emit(
                    "model_fallback",
                    stage="rewrite",
                    model=model,
                    next_model=models[index + 1],
                    reason=redact(str(exc)),
                )
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No rewrite models configured")


def parse_json_reply(text: str) -> dict:
    """JSON mode should return a bare object, but tolerate code fences and stray prose."""
    cleaned = text.strip()
    fenced = _FENCE.match(cleaned)
    if fenced:
        cleaned = fenced.group(1)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"rewrite reply is not JSON ({len(text)} chars)")
        data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("rewrite reply is not a JSON object")
    return data


def _plan_heuristic(question: str, docs: list[dict]) -> QueryPlan:
    comparison = bool(_COMPARISON.search(question)) and len(docs) >= 2
    if comparison:
        return QueryPlan(
            standalone=question,
            is_comparison=True,
            sub_queries=[{"doc_id": doc["doc_id"], "query": question} for doc in docs],
        )
    return QueryPlan(
        standalone=question,
        is_comparison=False,
        sub_queries=[{"doc_id": doc["doc_id"], "query": question} for doc in docs],
    )


def _rerank_one(session_id: str, query: str, doc_id: str | None = None, allowed_doc_ids: list[str] | None = None, sub_index: int = 0):
    candidates = hybrid_search(session_id, query, doc_id=doc_id, allowed_doc_ids=allowed_doc_ids)
    settings = get_settings()
    model = settings.RERANK_MODEL
    with stage("rerank", sub_query=sub_index, doc_id=short_id(doc_id), candidates=len(candidates), model=model) as info:
        if not candidates:
            info.update(top_score=0.0, top=[])
            return []
        try:
            raw = get_reranker().rerank(
                model=model,
                query=query,
                documents=[doc.page_content for doc in candidates],
                top_n=len(candidates),
            )
        except Exception as exc:
            if is_rate_limited(exc):
                raise RateLimitedError() from exc
            if is_overloaded(exc):
                raise UpstreamOverloadedError() from exc
            raise
        if isinstance(raw, list):
            ranked = raw
        else:
            ranked = [{"index": item.index, "relevance_score": item.relevance_score} for item in raw.results]
        scored = [(float(item["relevance_score"]), candidates[item["index"]]) for item in ranked]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        info["top_score"] = round(scored[0][0], 4) if scored else 0.0
        info["top"] = [
            [round(score, 4), doc.metadata.get("filename", ""), doc.metadata.get("page")]
            for score, doc in scored[: settings.RERANK_LOG_TOP_K]
        ]
    return scored


def hybrid_search(session_id: str, query: str, doc_id: str | None = None, allowed_doc_ids: list[str] | None = None) -> list:
    settings = get_settings()
    metadata_filter = None
    if doc_id:
        metadata_filter = {"doc_id": doc_id}
    elif allowed_doc_ids:
        metadata_filter = {"doc_id": {"$in": list(allowed_doc_ids)}}
    with stage("dense_search", doc_id=short_id(doc_id), k=settings.HYBRID_K) as info:
        try:
            dense_hits = dense_search(session_id, query, k=settings.HYBRID_K, where=metadata_filter)
        except Exception as exc:
            reason = redact(str(exc))
            _dense_degraded.set(True)
            info["degraded"] = True
            info["error"] = reason
            logger.warning("dense search failed, falling back to BM25 keyword search only: %s", reason)
            emit("dense_search_degraded", level="warning", doc_id=short_id(doc_id), reason=reason)
            dense_hits = []
        info["hits"] = len(dense_hits)
    with stage("bm25_search", doc_id=short_id(doc_id), k=settings.HYBRID_K) as info:
        bm25 = get_bm25(session_id, doc_id=doc_id, allowed_doc_ids=None if doc_id else allowed_doc_ids)
        sparse_hits = list(bm25.invoke(query)) if bm25 is not None else []
        info["hits"] = len(sparse_hits)
    return _fuse(dense_hits, sparse_hits, settings.DENSE_WEIGHT, settings.BM25_WEIGHT)


def _fuse(dense: list, sparse: list, dense_weight: float, sparse_weight: float) -> list:
    scores: dict[str, float] = {}
    documents = {}
    for weight, ranked in ((dense_weight, dense), (sparse_weight, sparse)):
        for rank, doc in enumerate(ranked, start=1):
            key = str(doc.metadata.get("chunk_id") or id(doc))
            documents[key] = doc
            scores[key] = scores.get(key, 0.0) + weight / (60 + rank)
    order = sorted(scores, key=scores.get, reverse=True)
    return [documents[key] for key in order]


def _select(scored: list[tuple[float, object]]) -> list:
    if not scored:
        return []
    settings = get_settings()
    best = scored[0][0]
    kept = []
    for score, doc in scored:
        if settings.RERANK_RELATIVE_CUTOFF > 0 and best and score < best * settings.RERANK_RELATIVE_CUTOFF:
            continue
        kept.append(doc)
        if len(kept) >= settings.RERANK_MAX_N:
            break
    return kept


def _dedupe(docs: list) -> list:
    seen = set()
    unique = []
    for doc in docs:
        key = str(doc.metadata.get("chunk_id") or id(doc))
        if key in seen:
            continue
        seen.add(key)
        unique.append(doc)
    return unique
