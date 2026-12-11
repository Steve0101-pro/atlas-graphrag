from __future__ import annotations

import logging
import uuid
from functools import lru_cache

import redis
from fastapi import APIRouter, Depends, HTTPException, status

from app.agents.workflow import run_agent
from app.core.auth import AuthenticatedPrincipal, require_permissions
from app.queue.query_controls import (
    QueryRequestRateLimiter,
    QueryResponseCache,
    create_query_redis_client,
)
from app.queue.query_jobs import QueryJobQueue, QueryQueueFullError
from app.review.shadow_review import record_shadow_review
from app.schemas.query import QueryRequest, QueuedQueryRequest

router = APIRouter(prefix="/query", tags=["query"])
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _query_job_queue() -> QueryJobQueue:
    return QueryJobQueue()


@lru_cache(maxsize=1)
def _query_redis_client() -> redis.Redis:
    return create_query_redis_client()


def _admit_query() -> None:
    try:
        allowed, retry_after = QueryRequestRateLimiter(_query_redis_client()).acquire()
    except (redis.RedisError, RuntimeError) as exc:
        LOGGER.exception("Could not check the query request rate limit.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Query admission control is unavailable.",
        ) from exc
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Query request limit exceeded. Retry after the indicated delay.",
            headers={"Retry-After": str(retry_after)},
        )


def _cached_query_response(
    payload: QueryRequest,
    tenant_id: str,
) -> dict | None:
    try:
        return QueryResponseCache(_query_redis_client()).get(
            payload.query,
            tenant_id=tenant_id,
            top_k=payload.top_k,
            include_graph=payload.include_graph,
        )
    except (redis.RedisError, RuntimeError, ValueError) as exc:
        LOGGER.exception("Could not read the query response cache.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Query cache is unavailable.",
        ) from exc


def _store_query_response(
    payload: QueryRequest,
    response: dict,
    tenant_id: str,
) -> None:
    try:
        QueryResponseCache(_query_redis_client()).set(
            payload.query,
            tenant_id=tenant_id,
            top_k=payload.top_k,
            include_graph=payload.include_graph,
            response=response,
        )
    except (redis.RedisError, RuntimeError, TypeError, ValueError):
        LOGGER.exception("Could not store the successful query response in cache.")


@router.post("/jobs", status_code=status.HTTP_202_ACCEPTED)
def submit_query_job(
    payload: QueuedQueryRequest,
    principal: AuthenticatedPrincipal = Depends(require_permissions("query:run")),
) -> dict[str, str]:
    try:
        queue = _query_job_queue()
        tenant_id = principal.tenant_id
        cached_response = _cached_query_response(payload, tenant_id)
        if cached_response is not None:
            cached_response["query"] = payload.query
            cached_response["cache"] = "hit"
            job_id = queue.submit_cached_response(
                cached_response,
                tenant_id=tenant_id,
            )
            record_shadow_review(
                request_id=job_id,
                tenant_id=tenant_id,
                query=payload.query,
                results=cached_response.get("results", []),
                contexts=cached_response.get("contexts", []),
                answer=cached_response.get("answer", ""),
                citations=cached_response.get("citations", []),
            )
            return {
                "job_id": job_id,
                "status": "succeeded",
                "status_url": f"/query/jobs/{job_id}",
            }
        job_id = queue.submit(
            {
                "query": payload.query,
                "top_k": payload.top_k,
                "include_graph": payload.include_graph,
                "tenant_id": tenant_id,
            }
        )
    except QueryQueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="The query queue is full. Retry after queued work is processed.",
        ) from exc
    except (redis.RedisError, RuntimeError) as exc:
        LOGGER.exception("Could not enqueue query.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The query queue is unavailable.",
        ) from exc
    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/query/jobs/{job_id}",
    }


@router.get("/jobs/{job_id}")
def get_query_job(
    job_id: str,
    principal: AuthenticatedPrincipal = Depends(require_permissions("query:read")),
) -> dict:
    try:
        job = _query_job_queue().get(job_id, tenant_id=principal.tenant_id)
    except (redis.RedisError, RuntimeError) as exc:
        LOGGER.exception("Could not read query job %s.", job_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The query queue is unavailable.",
        ) from exc
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Query job not found.")
    return job


@router.post("")
def query_documents(
    payload: QueryRequest,
    principal: AuthenticatedPrincipal = Depends(require_permissions("query:run")),
) -> dict:
    tenant_id = principal.tenant_id
    cached_response = _cached_query_response(payload, tenant_id)
    if cached_response is not None:
        cached_response["query"] = payload.query
        cached_response["cache"] = "hit"
        record_shadow_review(
            request_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            query=payload.query,
            results=cached_response.get("results", []),
            contexts=cached_response.get("contexts", []),
            answer=cached_response.get("answer", ""),
            citations=cached_response.get("citations", []),
        )
        return cached_response

    _admit_query()
    request_id = str(uuid.uuid4())
    state = run_agent(
        payload.query,
        top_k=payload.top_k,
        include_graph=payload.include_graph,
        tenant_id=tenant_id,
    )
    response = {
        "query": payload.query,
        "results": state["results"],
        "contexts": state["contexts"],
        "answer": state["answer"],
        "citations": state["citations"],
        "needs_review": state["needs_review"],
    }
    record_shadow_review(
        request_id=request_id,
        tenant_id=tenant_id,
        query=payload.query,
        results=state["results"],
        contexts=state["contexts"],
        answer=state["answer"],
        citations=state["citations"],
    )
    _store_query_response(payload, response, tenant_id=tenant_id)
    return response
