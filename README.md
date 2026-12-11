# Agentic GraphRAG

An API and worker-based retrieval-augmented generation service. It ingests
documents into PostgreSQL, Pinecone, and FalkorDB; retrieves and reranks
evidence; then uses a LangGraph workflow and NVIDIA-hosted models to produce
answers with validated source citations.

## Contents

- [Capabilities](#capabilities)
- [Architecture](#architecture)
- [Request and data flows](#request-and-data-flows)
- [Repository map](#repository-map)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Auth0 and tenant identity](#auth0-and-tenant-identity)
- [Run locally](#run-locally)
- [HTTP API](#http-api)
- [Document ingestion and parsing](#document-ingestion-and-parsing)
- [Retrieval, generation, and citations](#retrieval-generation-and-citations)
- [Stores and consistency](#stores-and-consistency)
- [Asynchronous queries and Redis controls](#asynchronous-queries-and-redis-controls)
- [Observability and shadow review](#observability-and-shadow-review)
- [Evaluation and smoke tests](#evaluation-and-smoke-tests)
- [Operator commands](#operator-commands)
- [Troubleshooting](#troubleshooting)

## Capabilities

- **Durable ingestion jobs:** upload requests are stored in PostgreSQL and
  processed by a separate worker, with retry and lease recovery.
- **Idempotent ingestion:** identical source bytes uploaded for the same
  tenant reuse an already indexed document rather than re-indexing it.
- **Parent/child chunking:** small child chunks support retrieval; larger,
  section-aware parent chunks provide grounded generation context.
- **Hybrid retrieval:** Pinecone dense vector search and PostgreSQL-backed
  BM25 results are combined using reciprocal-rank fusion (RRF) by child ID.
  Graph search can add entity/relation results. NVIDIA reranking orders the
  final candidates.
- **Grounded answers:** a typed LangGraph workflow gathers evidence and
  generates an answer using NVIDIA models. A restricted, read-only
  `search_knowledge_base` tool can be used at most once per query.
- **Citation validation and repair:** inline citation markers are checked
  against supplied evidence. One repair generation is attempted when citations
  are absent or invalid; ungrounded generated prose is not returned if repair
  fails.
- **Separate synchronous and queued query paths:** Redis backs query jobs,
  exact-query response caching, and a global processing-rate limit.
- **Cross-store operations:** document deletion, staged re-indexing,
  reconciliation, repair, and carefully verified orphan-vector cleanup are
  explicit operator commands.
- **Observability:** LangSmith traces LangGraph runs and Logfire instruments
  application activity; payload capture is hidden by default.
- **Shadow review:** deterministic evidence/risk signals are persisted for
  calibration only. They neither delay nor change user responses.

## Architecture

```mermaid
flowchart LR
    Client[Client / operator]
    API[FastAPI]
    IngestWorker[Ingestion worker]
    QueryWorker[Query worker]
    Graph[LangGraph workflow]
    Retrieval[Hybrid retrieval]
    NVIDIA[NVIDIA APIs<br/>embeddings, reranking, generation]
    Gateway[Optional Cloudflare AI Gateway]
    PG[(PostgreSQL<br/>source bytes, text, chunks, jobs, review signals)]
    Pinecone[(Pinecone<br/>primary and recovery child vectors)]
    Falkor[(FalkorDB<br/>document and knowledge graph)]
    Redis[(Redis<br/>query jobs, cache, rate limit)]
    LS[LangSmith]
    LF[Logfire]

    Client --> API
    API -->|upload jobs| PG
    IngestWorker --> PG
    IngestWorker --> NVIDIA
    IngestWorker --> Pinecone
    IngestWorker --> Falkor
    API -->|synchronous query| Graph
    API -->|enqueue / status| Redis
    QueryWorker --> Redis
    QueryWorker --> Graph
    Graph --> Retrieval
    Retrieval --> PG
    Retrieval --> Pinecone
    Retrieval --> Falkor
    Retrieval --> NVIDIA
    Graph --> NVIDIA
    NVIDIA -. optional routing .-> Gateway
    API -->|shadow signals| PG
    Graph -. tracing .-> LS
    API -. instrumentation .-> LF
    IngestWorker -. instrumentation .-> LF
    QueryWorker -. instrumentation .-> LF
```

### Component responsibilities

| Component | Responsibility |
| --- | --- |
| FastAPI (`app/main.py`) | Health, upload/job, and query endpoints |
| Ingestion worker | Claims durable PostgreSQL jobs, parses and chunks documents, writes the stores, retries failures |
| Query worker | Consumes Redis Stream jobs and runs the same query workflow used by synchronous requests |
| PostgreSQL | Source bytes, extracted text, parent/child chunks and provenance, document/job state, and shadow-review events |
| Pinecone | Child-chunk embeddings in primary and recovery indexes |
| FalkorDB | Document, parent, child, entity, and relation graph nodes and edges |
| Redis | Query queue and job status, response cache, and query admission/rate limiting |
| NVIDIA APIs | Embedding, reranking, and answer generation |
| Cloudflare AI Gateway | Optional routing layer for the NVIDIA embedding, reranking, and generation requests |
| LangSmith / Logfire | Workflow tracing and application observability, respectively |

PostgreSQL is the source of truth for document text, chunks, and provenance.
Pinecone and FalkorDB are derived indexes. Query jobs, cache, and rate-limit
state use the separately configured `QUERY_QUEUE_REDIS_URL`.

## Request and data flows

### Ingestion

1. `POST /documents/upload` validates and stores a non-empty upload in a
   PostgreSQL-backed job, returning HTTP 202 and a job ID.
2. The ingestion worker claims the job using PostgreSQL row locking and a
   renewable lease.
3. The parser extracts page content. The pipeline chunks it into child chunks,
   groups those into parent chunks, and records page/heading/source-span
   provenance.
4. PostgreSQL persists source bytes and canonical text/chunk records. The
   worker embeds children and mirrors their vectors to primary and recovery
   Pinecone indexes, then writes the document/chunk/entity graph to FalkorDB.
5. A repeated upload of the same bytes in the same tenant can complete against
   the existing fully indexed document. Failed jobs retry with exponential
   backoff; operators can explicitly restart exhausted jobs.

### Query

1. A synchronous request uses `POST /query`; an asynchronous request uses
   `POST /query/jobs` and is consumed by a query worker.
2. Uncached work is admitted by Redis controls, then LangGraph invokes hybrid
   retrieval.
3. Dense Pinecone and BM25 child hits are fused by child ID. Optional graph
   search adds graph results; candidates are then reranked.
4. Retrieved child evidence is grouped by document and parent. The full parent
   text is supplied to generation with the associated child IDs and source
   provenance.
5. Citation markers are checked against the supplied contexts. Successful
   answers and evidence are returned, cached, and assessed by shadow review.

## Repository map

```text
app/
  agents/                 Typed LangGraph state, workflow, and nodes
  api/routes/             Health, documents, and query HTTP routes
  core/                   Settings, AI Gateway routing, observability
  db/                     PostgreSQL, Pinecone, and FalkorDB access
  evaluation/             Fixture and live retrieval evaluation
  generation/             Prompts, NVIDIA generation, citation validation
  ingestion/               Parser, chunking, and embedding pipeline
  queue/                  Query Redis queue, cache, and rate limiting
  retrieval/               BM25, graph search, fusion, reranking, service
  review/                  Deterministic shadow-review signals
  workers/                 Ingestion, query, and document-admin workers
data/
  evaluation/              Synthetic retrieval evaluation cases
  tokenizers/              Bundled Nemotron tokenizer file
tests/
  unit/                    Unit tests
  integration/             Opt-in service smoke tests
.env.example               Supported environment variables and defaults
requirements.txt           Runtime dependencies
requirements-dev.txt       Development dependency additions
```

## Requirements

- Python version compatible with the installed dependency set.
- PostgreSQL reachable through `DATABASE_URL`.
- FalkorDB reachable through `FALKORDB_URL`.
- Pinecone API key and a primary index name.
- NVIDIA API access for embeddings, reranking, and answer generation.
- LibreOffice available as `soffice`/`libreoffice` for DOCX, HTML, and TXT
  conversion.
- A separate Redis 6.2+ instance for query queues, caching, and rate limiting.
  Configure its connection with `QUERY_QUEUE_REDIS_URL`.
- Optional: Cloudflare AI Gateway credentials and provider configuration;
  LangSmith and Logfire credentials for hosted observability.

The project uses pip-based dependency installation from the checked-in
requirements files.

## Configuration

Use the checked-in environment template as the source of truth:

```powershell
Copy-Item .env.example .env
```

Set credentials and service URLs in `.env`, which must remain local and must
not be committed. Do not copy real secrets into `.env.example`.

### Model and generation settings

| Variable | Purpose |
| --- | --- |
| `NVIDIA_API_KEY` | NVIDIA API credential |
| `NVIDIA_API_BASE_URL` | NVIDIA embeddings/generation base URL |
| `NVIDIA_EMBED_MODEL`, `EMBED_DIM` | Embedding model and primary vector dimension |
| `NVIDIA_PRIMARY_MODEL`, `NVIDIA_FALLBACK_MODEL` | Generation model order |
| `AGENT_GENERATION_MAX_RETRIES` | Bounded retry limit for transient generation errors |
| `AGENT_GENERATION_TIMEOUT_SECONDS`, `AGENT_GENERATION_DEADLINE_SECONDS` | Per-request timeout and total generation deadline |
| `NVIDIA_RERANK_API_BASE_URL`, `NVIDIA_RERANK_MODEL` | Reranking endpoint and model |
| `NVIDIA_RERANK_TRUNCATE` | Provider truncation mode (`NONE` or `END`) |
| `AI_REQUEST_TIMEOUT_SECONDS` | AI Gateway request timeout |
| `GRAPH_EXTRACTION_ENABLED` | Enable graph entity/relation extraction |

### Stores and ingestion settings

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL connection URL |
| `AUTH0_DOMAIN`, `AUTH0_AUDIENCE` | Auth0 issuer domain and API audience used to validate access tokens |
| `KNOWLEDGE_STORE` | Graph-store selection (default `falkordb`) |
| `FALKORDB_URL`, `FALKORDB_GRAPH_NAME` | FalkorDB connection and graph name |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` | Primary Pinecone credentials/index |
| `PINECONE_FALLBACK_INDEX_NAME`, `PINECONE_FALLBACK_DIMENSION` | Recovery index and dimension |
| `PINECONE_CLOUD`, `PINECONE_REGION`, `PINECONE_READY_TIMEOUT` | Primary-index provisioning settings |
| `DOCUMENT_PARSER` | Parser selection; currently `pymupdf4llm` |
| `MAX_UPLOAD_SIZE_MIB` | Maximum accepted upload size |
| `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `PARENT_CHUNK_SIZE_TOKENS` | Child/parent chunk sizes |
| `CHUNK_TOKENIZER` | Path to local tokenizer JSON or explicit degraded option `lexical_estimate` |
| `RETRIEVAL_TOP_K`, `RETRIEVAL_MAX_ATTEMPTS` | Retrieval controls |
| `RETRIEVAL_FUSION_STRATEGY` | `rrf` (default) or rollback option `legacy_max` |

### Optional gateway, query, and observability settings

| Variable | Purpose |
| --- | --- |
| `CLOUDFLARE_AI_GATEWAY_ENABLED` | Route supported NVIDIA requests through Cloudflare |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_AI_GATEWAY_ID`, `CLOUDFLARE_AI_GATEWAY_TOKEN` | Gateway account, ID, and Run token |
| `CLOUDFLARE_NVIDIA_INTEGRATE_PROVIDER`, `CLOUDFLARE_NVIDIA_RERANK_PROVIDER` | Custom-provider slugs (without `custom-`) |
| `QUERY_QUEUE_REDIS_URL` | Redis connection for query jobs, cache, and rate limiter |
| `QUERY_QUEUE_MAX_SIZE`, `QUERY_WORKER_CONCURRENCY` | Outstanding queue bound and per-process worker concurrency |
| `QUERY_JOB_RETENTION_SECONDS`, `QUERY_JOB_RECOVERY_IDLE_SECONDS` | Job/result retention and stream recovery idle period |
| `QUERY_REQUESTS_PER_MINUTE` | Global processing admission limit |
| `QUERY_CACHE_TTL_SECONDS` | Successful response cache lifetime |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT` | LangSmith tracing configuration |
| `LANGSMITH_HIDE_INPUTS`, `LANGSMITH_HIDE_OUTPUTS` | Hide trace inputs/outputs (enabled by default) |
| `LOGFIRE_ENABLED`, `LOGFIRE_TOKEN`, `LOGFIRE_SERVICE_NAME` | Logfire configuration |
| `SHADOW_REVIEW_ENABLED` | Enable/disable shadow-review event recording |

Defaults and validation constraints are defined in
[`app/core/config.py`](app/core/config.py); the complete variable template is
[`.env.example`](.env.example).

## Auth0 and tenant identity

The API validates bearer access tokens using Auth0's JWKS and requires a
valid issuer, configured audience, expiry, subject, and Auth0 Organization
claim (`org_id`). Set `AUTH0_DOMAIN` to the Auth0 tenant domain, such as
`example.us.auth0.com`, and `AUTH0_AUDIENCE` to the identifier of your Auth0
API. The tenant scope used by the application is the verified `org_id`; it is
not accepted from the request body or a caller-provided tenant header.

In Auth0, create an API and enable Organizations for the application. Users
must obtain access tokens in the context of an Organization; tokens without a
valid `org_id` are rejected. API routes also enforce these permissions from the
verified token's `permissions` and `scope` claims:

| Permission | Route access |
| --- | --- |
| `query:run` | `POST /query` and `POST /query/jobs` |
| `query:read` | `GET /query/jobs/{job_id}` |
| `documents:read` | `GET /documents/jobs/{job_id}` |
| `documents:upload` | `POST /documents/upload` |
| `documents:retry` | `POST /documents/jobs/{job_id}/retry` |

Enable **RBAC** and **Add Permissions in the Access Token** for the Auth0 API,
then define the permissions above. Configure Organization-scoped roles and
assign permissions to them:

| Organization role | Permissions |
| --- | --- |
| `org_member` | `query:run`, `query:read`, `documents:read` |
| `org_admin` | All five permissions |

Assign roles to members separately within each Organization. Auth0 Organization
Roles availability depends on the tenant plan and may require Early Access. If
it is unavailable, do not replace it with tenant-wide roles for a multi-tenant
deployment: use per-Organization application-managed memberships or enable the
Auth0 feature before granting production access. M2M clients must separately
be granted only the API permissions they require and authorized for each
Organization they may access.

Missing/invalid tokens return 401, a missing Organization claim or insufficient
permissions returns 403, and incomplete Auth0 configuration or unavailable
JWKS returns 503. `GET /health` remains public; document and query routes
require the listed permissions.

### Migrating legacy `default`-tenant data

The migration command moves existing records from the legacy `default` tenant
into one Auth0 Organization. Configure the normal database, Pinecone, and
FalkorDB settings first. Run it from the project directory with the target
Organization ID:

```powershell
python -m app.workers.tenant_migration --target-tenant org_yourOrganizationId
```

This is a dry run: it reports PostgreSQL document/chunk/job/event counts and
whether the target tenant is empty and no ingestion job is running. It does
not inspect Pinecone/FalkorDB or update data. Before applying, stop the API and
workers, take verified backups of PostgreSQL and the external stores, and
review the dry-run output. The confirmed run validates the expected vectors in
both Pinecone indexes before updating them and the graph. Then explicitly apply:

```powershell
python -m app.workers.tenant_migration --target-tenant org_yourOrganizationId --confirm
```

PostgreSQL updates are transactional, but PostgreSQL, Pinecone, and FalkorDB
cannot be changed atomically together. If an external-store update is
interrupted, inspect and back up the stores before retrying; the command checks
existing vector tenant metadata so it can resume vectors already moved to the
target. Do not run this while ingestion workers or the API are serving traffic.

## Run locally

Run commands from the project directory in each PowerShell terminal. Create
and activate a virtual environment if one does not already exist. On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Configure `.env` and ensure PostgreSQL, FalkorDB, Redis, NVIDIA, and Pinecone
are reachable before starting the corresponding operations. The API and each
worker are separate processes:

```powershell
# Terminal 1: API (choose a free port; 8001 is used in this example)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001

# Terminal 2: document ingestion worker
python -m app.workers.ingestion_worker

# Terminal 3: query worker (needed for POST /query/jobs)
python -m app.workers.query_worker
```

The API health check is `GET http://127.0.0.1:8001/health`. Interactive API
documentation is available at `/docs` while the server is running.

## HTTP API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health endpoint |
| `POST` | `/documents/upload` | Queue a document upload; returns HTTP 202 and a job ID |
| `GET` | `/documents/jobs/{job_id}` | Get ingestion job status |
| `POST` | `/documents/jobs/{job_id}/retry` | Restart a failed ingestion job |
| `POST` | `/query` | Run a synchronous query |
| `POST` | `/query/jobs` | Queue a query and return HTTP 202 |
| `GET` | `/query/jobs/{job_id}` | Get queued-query status and result |

### Upload example

`POST /documents/upload` accepts a multipart form upload using the `file` field.
It rejects empty files and files over `MAX_UPLOAD_SIZE_MIB` (HTTP 413). The
response includes `job_id`, `status`, and `status_url`; poll the status URL
until the job completes. The ingestion worker must be running.

### Query example

```json
{
  "query": "What does the policy say about retention?",
  "top_k": 5,
  "include_graph": true
}
```

`top_k` is between 1 and 20 for API queries. Synchronous responses include
`query`, `results`, `contexts`, `answer`, `citations`, `needs_review`, and a
cache indicator on cache hits. Queued requests accept the same fields; poll
the returned `status_url` until the job is `succeeded` or `failed`. A
successful queued job contains the normal response under `result`.

**Tenant scope:** API tenant scope comes from the authenticated token's
`org_id`. The evaluation CLI accepts an explicit tenant ID.

## Document ingestion and parsing

### Parser implementation

The parser currently uses **PyMuPDF4LLM**. PDFs are parsed directly. DOCX,
HTML, HTM, and TXT uploads are converted to PDF with headless LibreOffice and
then parsed through that same path. The parser extracts documents locally.
Install LibreOffice and make
`soffice`/`libreoffice` available on `PATH` (or install it in the standard
Windows Program Files location).

The parser extracts page Markdown. Chunking preserves headings, page numbers,
paragraph/list/table/code-block structure, source offsets within extracted
page Markdown, and provenance IDs. It uses the bundled Nemotron tokenizer at
`data/tokenizers/nemotron-3.5-embed-1b/tokenizer.json`.
`CHUNK_TOKENIZER` can point to another local tokenizer JSON.
Missing/invalid tokenizer files fail clearly. The
`lexical_estimate` setting is an explicitly degraded development option, not
the normal tokenizer path.

Child chunks default to 384 tokens with 38-token overlap; parent chunks default
to 1536 tokens. These values can be changed through the variables in
[Configuration](#configuration). Chunk-tokenizer selection controls token
budgeting only; it is separate from NVIDIA's hosted embedding model.

The primary NVIDIA embedding model is configured for 2048 dimensions. The
default recovery Pinecone index is 1024-dimensional. Ingestion embeds and
mirrors child vectors to both indexes; vectors from different embedding models
are not interchangeable, so model changes require deliberate re-indexing.

## Retrieval, generation, and citations

1. The query embedding searches the primary Pinecone index; if primary vector
   search errors or returns no matches, retrieval can use the configured
   recovery index and its corresponding dimensions.
2. BM25 searches child text retrieved from PostgreSQL. Dense and lexical
   candidates are combined by reciprocal-rank fusion (RRF) on child ID.
   `RETRIEVAL_FUSION_STRATEGY=legacy_max` restores the previous raw-score merge
   for controlled validation.
3. Optional graph search contributes entity/relation candidates. The final
   candidate set is sent to NVIDIA NeMo Retriever for reranking. Provider
   failures and malformed reranker responses fail retrieval rather than
   silently returning fusion-only order.
4. Results include individual child hits. Parent contexts group hits by
   document and parent, return parent text once, and aggregate matched child
   IDs and provenance. Graph-only results remain in `results`; they do not
   create parent text contexts.
5. LangGraph generates from parent contexts using `NVIDIA_PRIMARY_MODEL`, with
   `NVIDIA_FALLBACK_MODEL` available if the primary request fails. Generation
   requests have bounded timeouts, an operation deadline, and configurable
   retries for transient network failures and HTTP 408, 425, 429, and 5xx
   responses. Non-transient failures are not retried.

If no parent contexts are found, generation is skipped and the response
explains that no relevant context was found. The workflow offers only one
allow-listed, read-only `search_knowledge_base` tool execution per request,
with bounded query input and the request's retrieval settings. Tool evidence
is merged with the original evidence before final generation.

Citation markers must refer to valid context positions with document and
parent IDs. If the first generated answer has no valid citations, one
citation-repair generation is attempted. If repair still fails, the response
uses a fixed human-review message, returns an empty citations list, and sets
`needs_review: true`; uncited generated prose is not returned. Valid citations
include document, parent, child, page, and source-span provenance and set
`needs_review: false`.

## Stores and consistency

### Storage roles

| Store | Data |
| --- | --- |
| PostgreSQL | Uploaded source bytes, extracted text, parent/child chunks, metadata and source provenance, document versions, ingestion/admin jobs, and shadow-review events |
| Pinecone primary index | Child vectors at the configured embedding dimension (default 2048) |
| Pinecone recovery index | Mirrored child vectors for recovery retrieval (default 1024 dimensions) |
| FalkorDB | Document/parent/child/entity/relation nodes and their relationships |
| Redis query instance | Query stream/jobs, successful response cache, and query rate-limit state |

PostgreSQL tables initialize through the repository.

### Re-indexing and deletion

Re-indexing is an operator-initiated staged operation: the new version is
written inactive to all stores; the current version stays searchable until
writes succeed; then the active PostgreSQL version is switched and cleanup of
the previous version is queued.

Deletion is also operator-initiated. It tombstones the document immediately
and excludes it from retrieval, then removes primary/recovery vectors and graph
content before deleting the PostgreSQL record. Failed jobs can be retried.
These administrative actions are not HTTP endpoints.

### Reconciliation and repair

`reconcile` performs a read-only cross-store report. It checks active
PostgreSQL child IDs against both Pinecone indexes, scans the indexes for
vectors whose IDs are absent from PostgreSQL, and compares graph content with
PostgreSQL-derived content. Full Pinecone enumeration is paginated and consumes
index read units.

`reconcile-graph` performs a read-only identity/property/relationship
comparison for active documents and can be limited to one document. `repair`
defaults to dry-run; with `--confirm`, it upserts only missing child vectors
and rebuilds a graph with identity discrepancies from PostgreSQL content. It
verifies again after changes and fails if discrepancies remain. Repair does
not handle inactive or incompletely indexed documents and does not clean up
orphan vectors.

Orphan-vector cleanup is never automatic. A candidate must be verified against
PostgreSQL; missing/malformed metadata is considered unverifiable, not
deletable. Confirmed deletion is audited and checked again immediately before
deleting the single vector. Persisted versions, child records, and pending,
running, or failed ingestion jobs protect a vector.

## Asynchronous queries and Redis controls

`POST /query` remains synchronous. For queued work, configure a dedicated
Redis 6.2+ endpoint in `QUERY_QUEUE_REDIS_URL` and run at least one query
worker:

```powershell
python -m app.workers.query_worker
```

`POST /query/jobs` returns HTTP 202 and a job ID; poll the `status_url` until
the job is `succeeded` or `failed`. Queue admission is bounded by
`QUERY_QUEUE_MAX_SIZE` (default 10,000 outstanding jobs, including active
jobs); each worker process handles up to `QUERY_WORKER_CONCURRENCY` jobs
(default 4). Full queues return HTTP 429.

Successful results are cached for exact normalized query matches, scoped by
tenant and retrieval options, for `QUERY_CACHE_TTL_SECONDS` (default 300
seconds). Cache hits on either query path avoid retrieval and model calls.
Newly ingested or re-indexed content may therefore not affect a matching
cached query until its TTL expires.

Uncached work uses the global rolling-window `QUERY_REQUESTS_PER_MINUTE`
limit (default 120 processed query starts per minute). Synchronous callers
receive HTTP 429 with `Retry-After` when the limit is reached; workers wait
for an available slot rather than dropping accepted jobs. Job results expire
after `QUERY_JOB_RETENTION_SECONDS` (default one day). Redis Streams recover
unacknowledged jobs after `QUERY_JOB_RECOVERY_IDLE_SECONDS`; a worker crash
can cause in-flight model work to run again.

Redis holds queued query text and cached responses. Use private networking,
authentication, TLS, persistence, and capacity appropriate to the data
classification. Queueing and caching reduce overload and duplicate work but
do not guarantee zero delay, zero rejection above configured capacity, or
uninterrupted completion of a burst.

## Observability and shadow review

LangSmith traces LangGraph workflows. Logfire provides application
instrumentation. The default configuration hides LangSmith inputs and outputs;
review the data handling and retention policy of any observability provider
before enabling broader capture. The API and workers use the same environment
configuration. Set `LOGFIRE_ENABLED=false` or disable `LANGSMITH_TRACING` to
turn off the respective instrumentation. Invalid provider credentials can
produce authentication errors (for example, Logfire HTTP 401); use the
provider's current valid token and do not put credentials in logs or source
control.

With `SHADOW_REVIEW_ENABLED=true`, deterministic rules assess successful
synchronous and queued queries, including cache hits. Initial signals include
high-impact terms and evidence/citation gaps. The event stores request and
tenant IDs, reason codes, and signal counts—not query text, answers, or
retrieved content. Persistence failures are logged and do not block responses.
Shadow review neither pauses requests nor makes approval decisions; no
enforced human-in-the-loop process is implemented.

Events are stored in `query_review_shadow_events`. An operator with database
access can inspect aggregated flag counts and reason codes:

```sql
SELECT flagged, reasons, COUNT(*)
FROM query_review_shadow_events
WHERE created_at >= NOW() - INTERVAL '7 days'
GROUP BY flagged, reasons
ORDER BY COUNT(*) DESC;
```

Set `SHADOW_REVIEW_ENABLED=false` to stop recording these assessments.

## Evaluation and smoke tests

### Deterministic evaluation

Run synthetic retrieval metrics without calling hosted models or configured
stores:

```powershell
python -m app.evaluation
```

The default dataset is
`data/evaluation/synthetic_retrieval_cases.json`. The report includes
document-level Precision@5 (fixed denominator 5), Hit Rate@5, Recall@5 and
Recall@10, MRR, graded nDCG@10, and binary MAP@10; it also reports per-query
scores and unweighted macro averages. Citation cases validate context
positions and document, parent, child, page, heading, and source-span
provenance. Synthetic fixtures validate metrics and report shape; they do not
measure production retrieval quality.

### Live retrieval evaluation

Provide a JSON dataset with query cases and judged document relevance grades,
then explicitly run live retrieval:

```powershell
python -m app.evaluation --live `
  --dataset data/evaluation/my_retrieval_set.json `
  --tenant-id YOUR_TENANT_ID `
  --top-k 10
```

Live mode replaces fixture results with actual retrieval results; it does not
run answer generation. It calls configured embeddings, reranking, PostgreSQL,
Pinecone, and optionally graph services, and can consume provider quota.
`--tenant-id` is required; `--top-k` must be 1-50; `--exclude-graph` disables
graph search. Use only a tenant you are authorized to evaluate.

### Unit tests

```powershell
python -m pytest tests/unit -q
```

Development dependencies are listed in `requirements-dev.txt`.

### Opt-in integration smoke tests

`tests/integration/test_staging_smoke.py` performs synthetic NVIDIA checks and
read-only PostgreSQL, Pinecone, and FalkorDB connectivity checks. Staging mode
requires `ENVIRONMENT=staging`. These tests run only when exactly one of
`RUN_STAGING_SMOKE=1` or `RUN_LIVE_SMOKE=1` is set:

```powershell
$env:ENVIRONMENT = "staging"
$env:RUN_STAGING_SMOKE = "1"
python -m pytest tests/integration/test_staging_smoke.py -q
```

For explicitly authorized live credentials, use the separate live switch:

```powershell
$env:RUN_LIVE_SMOKE = "1"
python -m pytest tests/integration/test_staging_smoke.py -q
```

Cloudflare-specific smoke tests are separately opt-in and send synthetic
embedding/generation/reranking inputs:

```powershell
$env:CLOUDFLARE_AI_GATEWAY_ENABLED = "true"
$env:RUN_CLOUDFLARE_SMOKE = "1"
python -m pytest tests/integration/test_cloudflare_smoke.py -q
```

Configure the Cloudflare gateway and both custom provider slugs before this
run. Live tests call external services and may consume provider quota.

## Operator commands

All commands below use the `default` tenant unless stated otherwise. Run them
from the project directory with the environment configured.

### Retry ingestion

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8001/documents/jobs/<job-id>/retry"
```

Only failed ingestion jobs can be retried through this endpoint.

### Delete or re-index a document

```powershell
python -m app.workers.document_admin delete --document-id <id> --tenant-id default
python -m app.workers.document_admin retry-delete --job-id <job-id>
python -m app.workers.document_admin reindex --document-id <id> --tenant-id default
python -m app.workers.document_admin retry-reindex --job-id <job-id>
```

These commands queue document administration jobs for an operator to run.

### Reconcile and repair

```powershell
# Full cross-store report; read-only, including paginated Pinecone scans
python -m app.workers.document_admin reconcile

# Graph identity check; optionally scope to a document
python -m app.workers.document_admin reconcile-graph
python -m app.workers.document_admin reconcile-graph --document-id <id>

# Dry run first; then explicitly apply a repair
python -m app.workers.document_admin repair --document-id <id>
python -m app.workers.document_admin repair --document-id <id> --confirm
```

### Inspect and clean orphan vectors

```powershell
# Enumerate candidates (full scan consumes Pinecone read units)
python -m app.workers.document_admin orphan-vectors --index all
python -m app.workers.document_admin orphan-vectors --index primary --prefix <prefix>

# Inspect one candidate without deleting
python -m app.workers.document_admin delete-orphan-vector --index primary --vector-id <id>

# Explicitly verify, audit, and delete one candidate
python -m app.workers.document_admin delete-orphan-vector --index primary --vector-id <id> --confirm
python -m app.workers.document_admin retry-orphan-vector --job-id <job-id> --confirm
```

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| Upload remains queued | Confirm `app.workers.ingestion_worker` is running and `DATABASE_URL` is reachable; inspect the job status/error. |
| DOCX/HTML/TXT parsing fails | Install LibreOffice; verify `soffice` or `libreoffice` is on `PATH`. |
| Tokenizer load failure | Confirm `CHUNK_TOKENIZER` points to a readable local tokenizer JSON. Use `lexical_estimate` only for explicitly degraded development operation. |
| Query queue unavailable | Verify `QUERY_QUEUE_REDIS_URL` points to the dedicated, reachable Redis 6.2+ service and the query worker is running. |
| Query cache hides new content | Wait for `QUERY_CACHE_TTL_SECONDS` or use a query that does not match the cached key. |
| No retrieved results | Confirm ingestion completed and the document is active for the selected tenant; verify PostgreSQL, Pinecone index dimensions, and provider credentials. |
| No citations / `needs_review: true` | Inspect retrieval contexts and generation output path. Citation repair is attempted once; if the model still fails validation, uncited prose is intentionally withheld. |
| NVIDIA request errors | Check `NVIDIA_API_KEY`, configured model names/endpoints, provider availability, quota, timeout/deadline settings, and optional Cloudflare provider slugs. |
| Logfire 401 | Replace `LOGFIRE_TOKEN` with a valid token for the configured Logfire project; do not print or commit it. |
| Cross-store inconsistencies | Run read-only `reconcile` / `reconcile-graph`; review the report before using the dry-run then confirmed `repair` workflow. |
