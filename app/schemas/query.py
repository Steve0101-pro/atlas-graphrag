from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    include_graph: bool = True


class QueuedQueryRequest(QueryRequest):
    query: str = Field(..., min_length=1, max_length=10000)


class RetrievalResult(BaseModel):
    query: str
    results: list[dict]
