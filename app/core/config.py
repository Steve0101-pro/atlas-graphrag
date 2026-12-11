from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_DEFAULT_CHUNK_TOKENIZER = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "tokenizers"
    / "nemotron-3.5-embed-1b"
    / "tokenizer.json"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "agentic-graphrag"
    environment: str = "development"

    auth0_domain: str | None = None
    auth0_audience: str | None = None

    nvidia_api_key: str | None = None
    nvidia_api_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_embed_model: str = "nvidia/nemotron-3.5-embed-1b"
    nvidia_primary_model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    nvidia_fallback_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b"
    agent_generation_max_retries: int = Field(default=1, ge=0, le=3)
    agent_generation_timeout_seconds: float = Field(default=30.0, gt=0, le=120)
    agent_generation_deadline_seconds: float = Field(default=90.0, gt=0, le=180)
    nvidia_rerank_api_base_url: str = "https://ai.api.nvidia.com/v1"
    nvidia_rerank_model: str = "nvidia/nemotron-3.5-rerank-8b"
    nvidia_rerank_truncate: Literal["NONE", "END"] = "NONE"
    embed_dim: int = 2048
    graph_extraction_enabled: bool = True

    knowledge_store: str = "falkordb"
    falkordb_url: str = "redis://localhost:6379"
    falkordb_graph_name: str = "agentic_graphrag"

    pinecone_api_key: str | None = None
    pinecone_index_name: str | None = None
    pinecone_fallback_index_name: str | None = "atlas-enterprise-nemotron35-embed-1024"
    pinecone_fallback_dimension: int = 1024
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_ready_timeout: int = 180

    database_url: str | None = None

    document_parser: str = "pymupdf4llm"
    max_upload_size_mib: int = Field(default=100, gt=0)
    chunk_size_tokens: int = 384
    chunk_overlap_tokens: int = 38
    chunk_tokenizer: str = str(_DEFAULT_CHUNK_TOKENIZER)
    parent_chunk_size_tokens: int = 1536
    retrieval_top_k: int = 8
    retrieval_max_attempts: int = 2
    retrieval_fusion_strategy: Literal["rrf", "legacy_max"] = "rrf"

    cloudflare_ai_gateway_enabled: bool = False
    cloudflare_account_id: str | None = None
    cloudflare_ai_gateway_id: str | None = None
    cloudflare_ai_gateway_token: str | None = None
    cloudflare_nvidia_integrate_provider: str | None = None
    cloudflare_nvidia_rerank_provider: str | None = None
    ai_request_timeout_seconds: float = Field(default=60.0, gt=0, le=180)

    query_queue_redis_url: str | None = None
    query_queue_max_size: int = Field(default=10000, gt=0, le=100000)
    query_worker_concurrency: int = Field(default=4, gt=0, le=64)
    query_job_retention_seconds: int = Field(default=86400, gt=0)
    query_job_recovery_idle_seconds: int = Field(default=900, gt=0)
    query_requests_per_minute: int = Field(default=120, gt=0, le=100000)
    query_cache_ttl_seconds: int = Field(default=300, gt=0, le=86400)

    langsmith_tracing: bool = True
    langsmith_api_key: str | None = None
    langsmith_project: str = "agentic-graphrag"
    langsmith_endpoint: str | None = None
    logfire_enabled: bool = True
    logfire_token: str | None = None
    logfire_service_name: str = "agentic-graphrag"
    shadow_review_enabled: bool = True


settings = Settings()
