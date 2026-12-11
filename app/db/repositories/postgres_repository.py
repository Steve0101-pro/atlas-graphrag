from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path
from typing import Any

from psycopg.errors import UniqueViolation
from psycopg_pool import ConnectionPool

from app.core.config import settings


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    content TEXT NOT NULL,
    original_bytes BYTEA NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    content_hash TEXT,
    hash_checked BOOLEAN NOT NULL DEFAULT FALSE,
    indexing_complete BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'active'
        CHECK (status IN ('active', 'deleting')),
    logical_document_id TEXT NOT NULL,
    version_number INTEGER NOT NULL DEFAULT 1,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    parent_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (document_id, parent_index)
);
CREATE TABLE IF NOT EXISTS child_chunks (
    child_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    parent_id TEXT NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    child_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    UNIQUE (document_id, child_index)
);
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL DEFAULT 'ingest',
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
    source_filename TEXT NOT NULL,
    source_bytes BYTEA NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 5,
    available_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_error TEXT,
    document_id TEXT,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    target_version_id TEXT,
    version_number INTEGER,
    worker_id TEXT,
    locked_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS orphan_vector_cleanup_jobs (
    job_id TEXT PRIMARY KEY,
    index_name TEXT NOT NULL,
    vector_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    classification_reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'running', 'succeeded', 'failed', 'skipped')),
    attempt_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    locked_at TIMESTAMPTZ,
    requested_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS query_review_shadow_events (
    request_id UUID PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    flagged BOOLEAN NOT NULL,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    signals JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS child_chunks_document_idx ON child_chunks(document_id);
CREATE INDEX IF NOT EXISTS child_chunks_parent_idx ON child_chunks(parent_id);
CREATE INDEX IF NOT EXISTS child_chunks_metadata_gin_idx ON child_chunks USING GIN(metadata);
CREATE INDEX IF NOT EXISTS ingestion_jobs_pending_idx
    ON ingestion_jobs (available_at, created_at) WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS ingestion_jobs_running_idx
    ON ingestion_jobs (locked_at) WHERE status = 'running';
CREATE UNIQUE INDEX IF NOT EXISTS orphan_vector_cleanup_active_idx
    ON orphan_vector_cleanup_jobs (index_name, vector_id)
    WHERE status IN ('pending', 'running', 'failed');
CREATE INDEX IF NOT EXISTS query_review_shadow_events_created_idx
    ON query_review_shadow_events (created_at);
CREATE INDEX IF NOT EXISTS query_review_shadow_events_flagged_created_idx
    ON query_review_shadow_events (created_at)
    WHERE flagged = TRUE;
"""

_CONTENT_HASH_INDEX = "documents_tenant_content_hash_idx"
_MIGRATION = """
ALTER TABLE documents ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_hash TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS hash_checked BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS indexing_complete BOOLEAN NOT NULL DEFAULT FALSE;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS status TEXT NOT NULL DEFAULT 'active';
ALTER TABLE documents ADD COLUMN IF NOT EXISTS logical_document_id TEXT;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS version_number INTEGER;
ALTER TABLE documents ADD COLUMN IF NOT EXISTS is_active BOOLEAN;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS job_type TEXT NOT NULL DEFAULT 'ingest';
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS target_version_id TEXT;
ALTER TABLE ingestion_jobs ADD COLUMN IF NOT EXISTS version_number INTEGER;
ALTER TABLE orphan_vector_cleanup_jobs ADD COLUMN IF NOT EXISTS locked_at TIMESTAMPTZ;
ALTER TABLE ingestion_jobs DROP CONSTRAINT IF EXISTS ingestion_jobs_job_type_check;
UPDATE documents
SET logical_document_id = COALESCE(logical_document_id, document_id),
    version_number = COALESCE(version_number, 1),
    is_active = COALESCE(is_active, status = 'active')
WHERE logical_document_id IS NULL OR version_number IS NULL OR is_active IS NULL;
ALTER TABLE documents ALTER COLUMN logical_document_id SET NOT NULL;
ALTER TABLE documents ALTER COLUMN version_number SET NOT NULL;
ALTER TABLE documents ALTER COLUMN is_active SET NOT NULL;
CREATE INDEX IF NOT EXISTS documents_active_version_tenant_idx
    ON documents (tenant_id, document_id)
    WHERE status = 'active' AND indexing_complete = TRUE AND is_active = TRUE;
CREATE INDEX IF NOT EXISTS ingestion_jobs_document_idx
    ON ingestion_jobs (document_id, status) WHERE job_type = 'delete';
UPDATE documents
SET tenant_id = COALESCE(NULLIF(metadata ->> 'tenant_id', ''), 'default')
WHERE tenant_id = 'default';
"""

_CHILD_SELECT = """
SELECT c.child_id, c.document_id, c.parent_id, c.child_index, c.text, c.metadata,
       p.text AS parent_text, p.metadata AS parent_metadata
FROM child_chunks AS c
JOIN parent_chunks AS p ON p.parent_id = c.parent_id
JOIN documents AS d ON d.document_id = c.document_id
"""


class PostgresRepository:
    def __init__(
        self,
        database_url: str | None = None,
        pool: ConnectionPool | None = None,
    ) -> None:
        connection_string = database_url or settings.database_url
        if pool is None and not connection_string:
            raise RuntimeError("DATABASE_URL is required for PostgreSQL document storage.")
        self._owns_pool = pool is None
        self._pool_opened = False
        self._pool = (
            pool
            if pool is not None
            else ConnectionPool(
                conninfo=str(connection_string),
                min_size=1,
                max_size=8,
                open=False,
            )
        )
        self._schema_ready = False
        self._schema_lock = threading.Lock()

    def close(self) -> None:
        if self._owns_pool and self._pool_opened:
            self._pool.close()
            self._pool_opened = False

    def record_query_shadow_review(
        self,
        request_id: str,
        tenant_id: str,
        flagged: bool,
        reasons: list[str],
        signals: dict[str, Any],
    ) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            connection.execute(
                """
                INSERT INTO query_review_shadow_events
                    (request_id, tenant_id, flagged, reasons, signals)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (request_id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    flagged = EXCLUDED.flagged,
                    reasons = EXCLUDED.reasons,
                    signals = EXCLUDED.signals,
                    updated_at = NOW()
                """,
                (
                    request_id,
                    tenant_id,
                    flagged,
                    json.dumps(reasons, ensure_ascii=False),
                    json.dumps(signals, ensure_ascii=False),
                ),
            )

    def persist_ingestion(
        self,
        document: dict[str, Any],
        original_bytes: bytes,
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        logical_document_id: str | None = None,
        version_number: int = 1,
        is_active: bool = True,
    ) -> bool:
        self._ensure_schema()
        document_id = str(document["document_id"])
        metadata = dict(document.get("metadata") or {})
        content_hash = str(document["content_hash"])
        stored_hash = content_hash if is_active else None
        logical_id = logical_document_id or document_id
        tenant_id = str(metadata.get("tenant_id") or "default")
        try:
            with self._pool.connection() as connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        """
                        INSERT INTO documents
                            (document_id, title, source_path, mime_type, content, original_bytes,
                             metadata, tenant_id, content_hash, hash_checked, indexing_complete,
                             logical_document_id, version_number, is_active)
                        VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, TRUE, FALSE,
                                %s, %s, %s)
                        ON CONFLICT (document_id) DO UPDATE SET
                            title = EXCLUDED.title,
                            source_path = EXCLUDED.source_path,
                            mime_type = EXCLUDED.mime_type,
                            content = EXCLUDED.content,
                            original_bytes = EXCLUDED.original_bytes,
                            metadata = EXCLUDED.metadata,
                            tenant_id = EXCLUDED.tenant_id,
                            content_hash = EXCLUDED.content_hash,
                            hash_checked = TRUE,
                            indexing_complete = FALSE
                        """,
                        (
                            document_id,
                            document.get("title") or "",
                            document.get("source_path") or "",
                            document.get("mime_type") or "application/octet-stream",
                            document.get("content") or "",
                            original_bytes,
                            json.dumps(metadata, ensure_ascii=False),
                            tenant_id,
                            stored_hash,
                            logical_id,
                            version_number,
                            is_active,
                        ),
                    )
                    cursor.execute(
                        "DELETE FROM parent_chunks WHERE document_id = %s",
                        (document_id,),
                    )
                    for parent in parents:
                        cursor.execute(
                            """
                            INSERT INTO parent_chunks
                                (parent_id, document_id, parent_index, text, metadata)
                            VALUES (%s, %s, %s, %s, %s::jsonb)
                            """,
                            (
                                parent["parent_id"],
                                document_id,
                                parent["parent_index"],
                                parent["text"],
                                json.dumps(parent.get("metadata") or {}, ensure_ascii=False),
                            ),
                        )
                    for child in children:
                        cursor.execute(
                            """
                            INSERT INTO child_chunks
                                (child_id, document_id, parent_id, child_index, text, metadata)
                            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                            """,
                            (
                                child["child_id"],
                                document_id,
                                child["parent_id"],
                                child["chunk_index"],
                                child["text"],
                                json.dumps(child.get("metadata") or {}, ensure_ascii=False),
                            ),
                        )
        except UniqueViolation as exc:
            if getattr(getattr(exc, "diag", None), "constraint_name", None) != _CONTENT_HASH_INDEX:
                raise
            return False
        return True

    def find_document_by_content_hash(
        self,
        tenant_id: str,
        content_hash: str,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                SELECT d.document_id, d.title, d.source_path, d.content_hash,
                       d.indexing_complete, d.status, d.logical_document_id,
                       d.version_number,
                       (SELECT COUNT(*) FROM parent_chunks p
                        WHERE p.document_id = d.document_id) AS parent_count,
                       (SELECT COUNT(*) FROM child_chunks c
                        WHERE c.document_id = d.document_id) AS chunk_count
                FROM documents d
                WHERE d.tenant_id = %s AND d.content_hash = %s
                  AND d.status = 'active' AND d.is_active = TRUE
                """,
                (tenant_id, content_hash),
            ).fetchone()
        if row is None:
            return None
        return {
            "document_id": row[0],
            "title": row[1],
            "source_path": row[2],
            "content_hash": row[3],
            "indexing_complete": bool(row[4]),
            "status": row[5],
            "logical_document_id": row[6],
            "version_number": int(row[7]),
            "parent_count": int(row[8]),
            "chunk_count": int(row[9]),
        }

    def mark_ingestion_complete(self, document_id: str, content_hash: str) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE documents
                SET indexing_complete = TRUE
                WHERE document_id = %s
                  AND (content_hash = %s OR metadata ->> 'content_hash' = %s)
                RETURNING document_id
                """,
                (document_id, content_hash, content_hash),
            ).fetchone()
        if row is None:
            raise RuntimeError(
                f"Could not mark document '{document_id}' complete for its current content hash."
            )

    def enqueue_ingestion_job(
        self,
        source_filename: str,
        source_bytes: bytes,
        metadata: dict[str, Any],
        max_attempts: int = 5,
    ) -> dict[str, Any]:
        self._ensure_schema()
        job_id = str(uuid.uuid4())
        tenant_id = str(metadata.get("tenant_id") or "default")
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                INSERT INTO ingestion_jobs
                    (job_id, source_filename, source_bytes, metadata, max_attempts, tenant_id)
                VALUES (%s, %s, %s, %s::jsonb, %s, %s)
                RETURNING job_id, status, attempt_count, max_attempts, available_at,
                          last_error, document_id, created_at, updated_at
                """,
                (
                    job_id,
                    source_filename,
                    source_bytes,
                    json.dumps(metadata, ensure_ascii=False),
                    max_attempts,
                    tenant_id,
                ),
            ).fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL did not return the newly created ingestion job.")
        return self._ingestion_job_from_row(row)

    def request_document_reindex(
        self,
        document_id: str,
        tenant_id: str,
        max_attempts: int = 5,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        job_id = str(uuid.uuid4())
        with self._pool.connection() as connection:
            document = connection.execute(
                """
                SELECT document_id, logical_document_id, version_number,
                       source_path, original_bytes, metadata
                FROM documents
                WHERE (document_id = %s OR logical_document_id = %s)
                  AND tenant_id = %s AND status = 'active'
                  AND indexing_complete = TRUE AND is_active = TRUE
                FOR UPDATE
                """,
                (document_id, document_id, tenant_id),
            ).fetchone()
            if document is None:
                return None

            logical_id = str(document[1])
            existing_job = connection.execute(
                """
                SELECT job_id, status, attempt_count, max_attempts, available_at,
                       last_error, document_id, created_at, updated_at
                FROM ingestion_jobs
                WHERE document_id = %s AND tenant_id = %s AND job_type = 'reindex'
                  AND status IN ('pending', 'running', 'failed')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (logical_id, tenant_id),
            ).fetchone()
            if existing_job is not None:
                return self._ingestion_job_from_row(existing_job)

            metadata = dict(document[5] or {})
            source_filename = str(
                metadata.get("original_filename")
                or Path(str(document[3]).replace("\\", "/")).name
                or "document.txt"
            )
            target_version_id = str(uuid.uuid4())
            version_number = int(document[2]) + 1
            row = connection.execute(
                """
                INSERT INTO ingestion_jobs
                    (job_id, job_type, document_id, tenant_id, target_version_id,
                     version_number, source_filename, source_bytes, metadata, max_attempts)
                VALUES (%s, 'reindex', %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                RETURNING job_id, status, attempt_count, max_attempts, available_at,
                          last_error, document_id, created_at, updated_at
                """,
                (
                    job_id,
                    logical_id,
                    tenant_id,
                    target_version_id,
                    version_number,
                    source_filename,
                    bytes(document[4]),
                    json.dumps(metadata, ensure_ascii=False),
                    max_attempts,
                ),
            ).fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL did not return the new document re-index job.")
        return {
            **self._ingestion_job_from_row(row),
            "target_version_id": target_version_id,
            "version_number": version_number,
        }

    def retry_document_reindex_job(self, job_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'pending', attempt_count = 0, available_at = NOW(),
                    last_error = NULL, worker_id = NULL, locked_at = NULL,
                    updated_at = NOW()
                WHERE job_id = %s AND status = 'failed' AND job_type = 'reindex'
                  AND EXISTS (
                      SELECT 1 FROM documents d
                      WHERE d.logical_document_id = ingestion_jobs.document_id
                        AND d.tenant_id = ingestion_jobs.tenant_id
                        AND d.status = 'active' AND d.is_active = TRUE
                        AND d.indexing_complete = TRUE
                  )
                RETURNING job_id, status, attempt_count, max_attempts, available_at,
                          last_error, document_id, created_at, updated_at
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                return None
            target = connection.execute(
                """
                SELECT target_version_id, version_number
                FROM ingestion_jobs
                WHERE job_id = %s
                """,
                (job_id,),
            ).fetchone()
        return {
            **self._ingestion_job_from_row(row),
            "target_version_id": target[0],
            "version_number": int(target[1]),
        }

    def get_ingestion_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        query = """
            SELECT job_id, status, attempt_count, max_attempts, available_at,
                   last_error, document_id, created_at, updated_at
            FROM ingestion_jobs
            WHERE job_id = %s
        """
        params: tuple[Any, ...] = (job_id,)
        if tenant_id is not None:
            query += " AND tenant_id = %s"
            params += (tenant_id,)
        with self._pool.connection() as connection:
            row = connection.execute(query, params).fetchone()
        return self._ingestion_job_from_row(row) if row is not None else None

    def retry_ingestion_job(
        self,
        job_id: str,
        tenant_id: str | None = None,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        query = """
            UPDATE ingestion_jobs
            SET status = 'pending', attempt_count = 0, available_at = NOW(),
                last_error = NULL, worker_id = NULL, locked_at = NULL,
                updated_at = NOW()
            WHERE job_id = %s AND status = 'failed' AND job_type = 'ingest'
        """
        params: tuple[Any, ...] = (job_id,)
        if tenant_id is not None:
            query += " AND tenant_id = %s"
            params += (tenant_id,)
        query += """
            RETURNING job_id, status, attempt_count, max_attempts, available_at,
                      last_error, document_id, created_at, updated_at
        """
        with self._pool.connection() as connection:
            row = connection.execute(query, params).fetchone()
        return self._ingestion_job_from_row(row) if row is not None else None

    def claim_next_ingestion_job(self, worker_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                WITH candidate AS (
                    SELECT job_id
                    FROM ingestion_jobs
                    WHERE status = 'pending' AND available_at <= NOW()
                    ORDER BY available_at, created_at
                    FOR UPDATE SKIP LOCKED
                    LIMIT 1
                )
                UPDATE ingestion_jobs AS job
                SET status = 'running', attempt_count = attempt_count + 1,
                    worker_id = %s, locked_at = NOW(), updated_at = NOW()
                FROM candidate
                WHERE job.job_id = candidate.job_id
                RETURNING job.job_id, job.job_type, job.document_id, job.source_filename,
                          job.source_bytes, job.metadata, job.attempt_count, job.max_attempts,
                          job.target_version_id, job.version_number
                """,
                (worker_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "job_id": row[0],
            "job_type": row[1],
            "document_id": row[2],
            "source_filename": row[3],
            "source_bytes": bytes(row[4]),
            "metadata": row[5] or {},
            "attempt_count": int(row[6]),
            "max_attempts": int(row[7]),
            "target_version_id": row[8],
            "version_number": int(row[9]) if row[9] is not None else None,
            "worker_id": worker_id,
        }

    def heartbeat_ingestion_job(self, job_id: str, worker_id: str) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE ingestion_jobs
                SET locked_at = NOW(), updated_at = NOW()
                WHERE job_id = %s AND status = 'running' AND worker_id = %s
                RETURNING job_id
                """,
                (job_id, worker_id),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Ingestion job '{job_id}' is no longer owned by this worker.")

    def complete_ingestion_job(
        self,
        job_id: str,
        worker_id: str,
        document_id: str,
    ) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'succeeded', document_id = %s, last_error = NULL,
                    worker_id = NULL, locked_at = NULL, updated_at = NOW()
                WHERE job_id = %s AND status = 'running' AND worker_id = %s
                RETURNING job_id
                """,
                (document_id, job_id, worker_id),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Ingestion job '{job_id}' is no longer owned by this worker.")

    def fail_ingestion_job(
        self,
        job_id: str,
        worker_id: str,
        error: str,
        retry_delay_seconds: int,
    ) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = CASE
                        WHEN attempt_count >= max_attempts THEN 'failed'
                        ELSE 'pending'
                    END,
                    available_at = NOW() + (%s * INTERVAL '1 second'),
                    last_error = %s, worker_id = NULL, locked_at = NULL,
                    updated_at = NOW()
                WHERE job_id = %s AND status = 'running' AND worker_id = %s
                RETURNING job_id
                """,
                (retry_delay_seconds, error[:2000], job_id, worker_id),
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Ingestion job '{job_id}' is no longer owned by this worker.")

    def recover_expired_ingestion_jobs(self, lease_seconds: int) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = CASE
                        WHEN attempt_count >= max_attempts THEN 'failed'
                        ELSE 'pending'
                    END,
                    available_at = NOW(), worker_id = NULL, locked_at = NULL,
                    last_error = COALESCE(last_error, 'Worker lease expired.'),
                    updated_at = NOW()
                WHERE status = 'running'
                  AND locked_at < NOW() - (%s * INTERVAL '1 second')
                """,
                (lease_seconds,),
            )

    @staticmethod
    def _ingestion_job_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "job_id": row[0],
            "status": row[1],
            "attempt_count": int(row[2]),
            "max_attempts": int(row[3]),
            "available_at": row[4],
            "last_error": row[5],
            "document_id": row[6],
            "created_at": row[7],
            "updated_at": row[8],
        }

    @staticmethod
    def _orphan_vector_cleanup_job_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "job_id": str(row[0]),
            "index_name": str(row[1]),
            "vector_id": str(row[2]),
            "document_id": str(row[3]),
            "version_id": str(row[4]),
            "classification_reason": str(row[5]),
            "status": str(row[6]),
            "attempt_count": int(row[7]),
            "last_error": row[8],
            "locked_at": row[9],
            "requested_by": str(row[10]),
            "created_at": row[11],
            "updated_at": row[12],
        }

    def request_document_deletion(
        self,
        document_id: str,
        tenant_id: str,
        max_attempts: int = 5,
    ) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            active = connection.execute(
                """
                SELECT document_id, logical_document_id
                FROM documents
                WHERE (document_id = %s OR logical_document_id = %s)
                  AND tenant_id = %s AND status = 'active'
                  AND is_active = TRUE AND indexing_complete = TRUE
                FOR UPDATE
                """,
                (document_id, document_id, tenant_id),
            ).fetchone()
            if active is not None:
                logical_id = str(active[1])
                active_reindex = connection.execute(
                    """
                    SELECT job_id FROM ingestion_jobs
                    WHERE document_id = %s AND tenant_id = %s AND job_type = 'reindex'
                      AND status IN ('pending', 'running')
                    LIMIT 1
                    """,
                    (logical_id, tenant_id),
                ).fetchone()
                if active_reindex is not None:
                    raise RuntimeError(
                        f"Document '{logical_id}' cannot be deleted while it is being re-indexed."
                    )

                versions = connection.execute(
                    """
                    UPDATE documents
                    SET status = 'deleting', is_active = FALSE, content_hash = NULL
                    WHERE logical_document_id = %s AND tenant_id = %s AND status = 'active'
                    RETURNING document_id
                    """,
                    (logical_id, tenant_id),
                ).fetchone()
                version_ids = [str(versions[0])] if versions is not None else []
                version_ids.extend(
                    str(version[0])
                    for version in connection.execute(
                        """
                        SELECT document_id
                        FROM documents
                        WHERE logical_document_id = %s AND tenant_id = %s
                          AND status = 'deleting'
                        """,
                        (logical_id, tenant_id),
                    ).fetchall()
                )
                for version_id in set(version_ids):
                    existing_job = connection.execute(
                        """
                        SELECT job_id FROM ingestion_jobs
                        WHERE document_id = %s AND tenant_id = %s AND job_type = 'delete'
                          AND status IN ('pending', 'running', 'failed')
                        LIMIT 1
                        """,
                        (version_id, tenant_id),
                    ).fetchone()
                    if existing_job is None:
                        connection.execute(
                            """
                            INSERT INTO ingestion_jobs
                                (job_id, job_type, document_id, tenant_id, source_filename,
                                 source_bytes, metadata, max_attempts)
                            VALUES (%s, 'delete', %s, %s, '', %s, %s::jsonb, %s)
                            """,
                            (
                                str(uuid.uuid4()),
                                version_id,
                                tenant_id,
                                b"",
                                json.dumps({"tenant_id": tenant_id}, ensure_ascii=False),
                                max_attempts,
                            ),
                        )
                target_version_id = str(active[0])
            else:
                target_version_id = document_id

            row = connection.execute(
                """
                SELECT job_id, status, attempt_count, max_attempts, available_at,
                       last_error, document_id, created_at, updated_at
                FROM ingestion_jobs
                WHERE document_id = %s AND tenant_id = %s AND job_type = 'delete'
                  AND status IN ('pending', 'running', 'failed')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (target_version_id, tenant_id),
            ).fetchone()
        return self._ingestion_job_from_row(row) if row is not None else None

    def retry_document_deletion_job(self, job_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'pending', attempt_count = 0, available_at = NOW(),
                    last_error = NULL, worker_id = NULL, locked_at = NULL,
                    updated_at = NOW()
                WHERE job_id = %s AND status = 'failed' AND job_type = 'delete'
                RETURNING job_id, status, attempt_count, max_attempts, available_at,
                          last_error, document_id, created_at, updated_at
                """,
                (job_id,),
            ).fetchone()
        return self._ingestion_job_from_row(row) if row is not None else None

    def activate_document_version(
        self,
        logical_document_id: str,
        version_document_id: str,
    ) -> list[str]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            staged = connection.execute(
                """
                SELECT tenant_id, logical_document_id, indexing_complete, is_active,
                       status, metadata ->> 'content_hash'
                FROM documents
                WHERE document_id = %s
                FOR UPDATE
                """,
                (version_document_id,),
            ).fetchone()
            if staged is None:
                raise RuntimeError(f"Staged document version '{version_document_id}' was not found.")
            if staged[1] != logical_document_id or staged[4] != "active":
                raise RuntimeError("The staged document version is not eligible for activation.")
            if not staged[2]:
                raise RuntimeError("The staged document version is not fully indexed.")
            if staged[3]:
                return []

            old_versions = connection.execute(
                """
                UPDATE documents
                SET status = 'deleting', is_active = FALSE, content_hash = NULL
                WHERE logical_document_id = %s AND tenant_id = %s
                  AND document_id <> %s AND is_active = TRUE AND status = 'active'
                RETURNING document_id
                """,
                (logical_document_id, staged[0], version_document_id),
            ).fetchall()
            activated = connection.execute(
                """
                UPDATE documents
                SET is_active = TRUE, content_hash = %s
                WHERE document_id = %s AND logical_document_id = %s
                  AND status = 'active' AND indexing_complete = TRUE
                RETURNING document_id
                """,
                (staged[5], version_document_id, logical_document_id),
            ).fetchone()
            if activated is None:
                raise RuntimeError(
                    f"Could not activate document version '{version_document_id}'."
                )

            for (old_document_id,) in old_versions:
                existing_job = connection.execute(
                    """
                    SELECT job_id FROM ingestion_jobs
                    WHERE document_id = %s AND job_type = 'delete'
                      AND status IN ('pending', 'running', 'failed')
                    LIMIT 1
                    """,
                    (old_document_id,),
                ).fetchone()
                if existing_job is None:
                    connection.execute(
                        """
                        INSERT INTO ingestion_jobs
                            (job_id, job_type, document_id, tenant_id, source_filename,
                             source_bytes, metadata)
                        VALUES (%s, 'delete', %s, %s, '', %s, %s::jsonb)
                        """,
                        (
                            str(uuid.uuid4()),
                            old_document_id,
                            staged[0],
                            b"",
                            json.dumps({"tenant_id": staged[0]}, ensure_ascii=False),
                        ),
                    )
        return [str(row[0]) for row in old_versions]

    def delete_document(self, document_id: str, tenant_id: str) -> None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                DELETE FROM documents
                WHERE document_id = %s AND tenant_id = %s AND status = 'deleting'
                RETURNING document_id
                """,
                (document_id, tenant_id),
            ).fetchone()
            if row is not None:
                return
            remaining = connection.execute(
                "SELECT status FROM documents WHERE document_id = %s AND tenant_id = %s",
                (document_id, tenant_id),
            ).fetchone()
        if remaining is not None:
            raise RuntimeError(
                f"Document '{document_id}' is still present and was not in deleting state."
            )

    def list_active_document_ids(self, tenant_id: str) -> set[str]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT document_id FROM documents
                WHERE tenant_id = %s AND status = 'active'
                  AND indexing_complete = TRUE AND is_active = TRUE
                """,
                (tenant_id,),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def tenant_migration_snapshot(
        self,
        source_tenant: str,
        target_tenant: str,
    ) -> dict[str, Any]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            target_row = connection.execute(
                "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                (target_tenant,),
            ).fetchone()
            document_rows = connection.execute(
                """
                SELECT document_id FROM documents
                WHERE tenant_id = %s ORDER BY document_id
                """,
                (source_tenant,),
            ).fetchall()
            job_rows = connection.execute(
                """
                SELECT COUNT(*),
                       COUNT(*) FILTER (WHERE status = 'running'),
                       COUNT(*) FILTER (WHERE status = 'pending')
                FROM ingestion_jobs
                WHERE tenant_id = %s
                """,
                (source_tenant,),
            ).fetchone()
            shadow_row = connection.execute(
                """
                SELECT COUNT(*) FROM query_review_shadow_events
                WHERE tenant_id = %s
                """,
                (source_tenant,),
            ).fetchone()
            parent_row = connection.execute(
                """
                SELECT COUNT(*) FROM parent_chunks p
                JOIN documents d ON d.document_id = p.document_id
                WHERE d.tenant_id = %s
                """,
                (source_tenant,),
            ).fetchone()
            document_ids = [str(row[0]) for row in document_rows]
            child_rows = (
                connection.execute(
                    """
                    SELECT child_id, document_id FROM child_chunks
                    WHERE document_id = ANY(%s) ORDER BY child_id
                    """,
                    (document_ids,),
                ).fetchall()
                if document_ids
                else []
            )
        return {
            "source_tenant": source_tenant,
            "target_tenant": target_tenant,
            "target_document_count": int(target_row[0]) if target_row else 0,
            "document_count": len(document_ids),
            "parent_count": int(parent_row[0]) if parent_row else 0,
            "document_ids": document_ids,
            "child_documents": {
                str(child_id): str(document_id)
                for child_id, document_id in child_rows
            },
            "job_count": int(job_rows[0]) if job_rows else 0,
            "running_job_count": int(job_rows[1]) if job_rows else 0,
            "pending_job_count": int(job_rows[2]) if job_rows else 0,
            "shadow_review_event_count": int(shadow_row[0]) if shadow_row else 0,
        }

    def migrate_tenant_data(
        self,
        source_tenant: str,
        target_tenant: str,
        expected_document_ids: set[str] | None = None,
    ) -> dict[str, int]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            with connection.transaction():
                connection.execute(
                    "LOCK TABLE documents, ingestion_jobs IN SHARE ROW EXCLUSIVE MODE"
                )
                target_row = connection.execute(
                    "SELECT COUNT(*) FROM documents WHERE tenant_id = %s",
                    (target_tenant,),
                ).fetchone()
                if target_row and int(target_row[0]):
                    raise RuntimeError(
                        f"Tenant '{target_tenant}' already has documents; "
                        "refusing to merge tenant data."
                    )

                running_row = connection.execute(
                    """
                    SELECT COUNT(*) FROM ingestion_jobs
                    WHERE tenant_id = %s AND status = 'running'
                    """,
                    (source_tenant,),
                ).fetchone()
                if running_row and int(running_row[0]):
                    raise RuntimeError(
                        "Ingestion jobs are still running for the source tenant. "
                        "Stop the workers and retry the migration."
                    )

                document_rows = connection.execute(
                    """
                    SELECT document_id FROM documents
                    WHERE tenant_id = %s ORDER BY document_id FOR UPDATE
                    """,
                    (source_tenant,),
                ).fetchall()
                document_ids = [str(row[0]) for row in document_rows]
                if (
                    expected_document_ids is not None
                    and set(document_ids) != expected_document_ids
                ):
                    raise RuntimeError(
                        "The source tenant's document set changed during migration. "
                        "Review the stores and rerun the migration."
                    )

                json_tenant = "jsonb_set(metadata, '{tenant_id}', to_jsonb(%s::text), true)"
                document_cursor = connection.execute(
                    f"""
                    UPDATE documents SET tenant_id = %s, metadata = {json_tenant}
                    WHERE tenant_id = %s
                    """,
                    (target_tenant, target_tenant, source_tenant),
                )
                parent_cursor = connection.execute(
                    f"""
                    UPDATE parent_chunks SET metadata = {json_tenant}
                    WHERE document_id = ANY(%s)
                    """,
                    (target_tenant, document_ids),
                )
                child_cursor = connection.execute(
                    f"""
                    UPDATE child_chunks SET metadata = {json_tenant}
                    WHERE document_id = ANY(%s)
                    """,
                    (target_tenant, document_ids),
                )
                job_cursor = connection.execute(
                    f"""
                    UPDATE ingestion_jobs
                    SET tenant_id = %s, metadata = {json_tenant}, updated_at = NOW()
                    WHERE tenant_id = %s
                    """,
                    (target_tenant, target_tenant, source_tenant),
                )
                shadow_cursor = connection.execute(
                    """
                    UPDATE query_review_shadow_events
                    SET tenant_id = %s, updated_at = NOW()
                    WHERE tenant_id = %s
                    """,
                    (target_tenant, source_tenant),
                )
        return {
            "documents": document_cursor.rowcount,
            "parents": parent_cursor.rowcount,
            "children": child_cursor.rowcount,
            "ingestion_jobs": job_cursor.rowcount,
            "shadow_review_events": shadow_cursor.rowcount,
        }

    def list_documents_for_reconciliation(self) -> list[dict[str, Any]]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT d.document_id, d.tenant_id, d.title,
                       (SELECT array_agg(c.child_id ORDER BY c.child_index)
                        FROM child_chunks c WHERE c.document_id = d.document_id),
                       (SELECT COUNT(*) FROM parent_chunks p
                        WHERE p.document_id = d.document_id),
                       (SELECT COUNT(*) FROM child_chunks c
                        WHERE c.document_id = d.document_id)
                FROM documents d
                WHERE d.status = 'active' AND d.indexing_complete = TRUE
                  AND d.is_active = TRUE
                ORDER BY d.document_id
                """
            ).fetchall()
        return [
            {
                "document_id": row[0],
                "tenant_id": row[1],
                "title": row[2],
                "child_ids": list(row[3] or []),
                "parent_count": int(row[4]),
                "child_count": int(row[5]),
            }
            for row in rows
        ]

    def get_document_content(self, document_id: str) -> str | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                SELECT content FROM documents
                WHERE document_id = %s AND status = 'active'
                  AND indexing_complete = TRUE AND is_active = TRUE
                """,
                (document_id,),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def find_existing_child_ids(self, child_ids: list[str]) -> set[str]:
        if not child_ids:
            return set()
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                "SELECT child_id FROM child_chunks WHERE child_id = ANY(%s)",
                (child_ids,),
            ).fetchall()
        return {str(row[0]) for row in rows}

    def classify_orphan_vector_candidates(
        self,
        candidates: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        vector_ids = [candidate["vector_id"] for candidate in candidates]
        document_ids = [candidate["document_id"] for candidate in candidates]
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                """
                WITH candidates AS (
                    SELECT * FROM unnest(%s::text[], %s::text[])
                    AS candidate(vector_id, document_id)
                )
                SELECT c.vector_id, c.document_id, d.logical_document_id,
                       d.version_number, d.status, d.is_active, d.indexing_complete,
                       child.document_id,
                       EXISTS (
                           SELECT 1 FROM ingestion_jobs job
                           WHERE job.status IN ('pending', 'running', 'failed')
                             AND (
                                 job.document_id = c.document_id
                                 OR job.target_version_id = c.document_id
                             )
                       )
                FROM candidates c
                LEFT JOIN documents d ON d.document_id = c.document_id
                LEFT JOIN child_chunks child ON child.child_id = c.vector_id
                """,
                (vector_ids, document_ids),
            ).fetchall()
        classifications: list[dict[str, Any]] = []
        for row in rows:
            child_exists = row[7] is not None
            document_exists = row[2] is not None
            has_retryable_job = bool(row[8])
            if child_exists:
                reason = "child_id_exists_in_postgres"
            elif document_exists:
                reason = "document_version_exists_in_postgres"
            elif has_retryable_job:
                reason = "ingestion_job_pending_running_or_failed"
            else:
                reason = "no_postgres_child_document_or_pending_job"
            classifications.append(
                {
                    "vector_id": str(row[0]),
                    "document_id": str(row[1]),
                    "version_id": str(row[1]),
                    "logical_document_id": (
                        str(row[2]) if row[2] is not None else None
                    ),
                    "version_number": int(row[3]) if row[3] is not None else None,
                    "document_status": row[4],
                    "is_active": bool(row[5]) if row[5] is not None else None,
                    "indexing_complete": (
                        bool(row[6]) if row[6] is not None else None
                    ),
                    "reason": reason,
                    "verified": True,
                    "eligible": not child_exists
                    and not document_exists
                    and not has_retryable_job,
                }
            )
        return classifications

    def enqueue_orphan_vector_cleanup(
        self,
        index_name: str,
        candidate: dict[str, Any],
        requested_by: str,
    ) -> dict[str, Any]:
        if not candidate.get("eligible") or not candidate.get("verified"):
            raise ValueError("Only PostgreSQL-verified orphan vectors can be queued.")
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                INSERT INTO orphan_vector_cleanup_jobs
                    (job_id, index_name, vector_id, document_id, version_id,
                     classification_reason, requested_by)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (index_name, vector_id)
                    WHERE status IN ('pending', 'running', 'failed')
                DO UPDATE SET updated_at = NOW()
                RETURNING job_id, index_name, vector_id, document_id, version_id,
                          classification_reason, status, attempt_count, last_error,
                          locked_at, requested_by, created_at, updated_at
                """,
                (
                    str(uuid.uuid4()),
                    index_name,
                    candidate["vector_id"],
                    candidate["document_id"],
                    candidate["version_id"],
                    candidate["reason"],
                    requested_by,
                ),
            ).fetchone()
        if row is None:
            raise RuntimeError("Could not record the orphan-vector cleanup request.")
        return self._orphan_vector_cleanup_job_from_row(row)

    def claim_orphan_vector_cleanup_job(self, job_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE orphan_vector_cleanup_jobs
                SET status = 'running', attempt_count = attempt_count + 1,
                    last_error = NULL, locked_at = NOW(), updated_at = NOW()
                WHERE job_id = %s
                  AND (
                      status IN ('pending', 'failed')
                      OR (
                          status = 'running'
                          AND (
                              locked_at IS NULL
                              OR locked_at < NOW() - INTERVAL '5 minutes'
                          )
                      )
                  )
                RETURNING job_id, index_name, vector_id, document_id, version_id,
                          classification_reason, status, attempt_count, last_error,
                          locked_at, requested_by, created_at, updated_at
                """,
                (job_id,),
            ).fetchone()
        return (
            self._orphan_vector_cleanup_job_from_row(row)
            if row is not None
            else None
        )

    def complete_orphan_vector_cleanup_job(
        self,
        job_id: str,
        status: str,
        last_error: str | None = None,
    ) -> dict[str, Any]:
        if status not in {"succeeded", "failed", "skipped"}:
            raise ValueError(f"Invalid orphan-vector cleanup status '{status}'.")
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                UPDATE orphan_vector_cleanup_jobs
                SET status = %s, last_error = %s, locked_at = NULL, updated_at = NOW()
                WHERE job_id = %s AND status = 'running'
                RETURNING job_id, index_name, vector_id, document_id, version_id,
                          classification_reason, status, attempt_count, last_error,
                          locked_at, requested_by, created_at, updated_at
                """,
                (status, last_error, job_id),
            ).fetchone()
        if row is None:
            raise RuntimeError(
                f"Orphan-vector cleanup job '{job_id}' was not in running state."
            )
        return self._orphan_vector_cleanup_job_from_row(row)

    def get_orphan_vector_cleanup_job(self, job_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                SELECT job_id, index_name, vector_id, document_id, version_id,
                       classification_reason, status, attempt_count, last_error,
                       locked_at, requested_by, created_at, updated_at
                FROM orphan_vector_cleanup_jobs
                WHERE job_id = %s
                """,
                (job_id,),
            ).fetchone()
        return (
            self._orphan_vector_cleanup_job_from_row(row)
            if row is not None
            else None
        )

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        self._ensure_schema()
        with self._pool.connection() as connection:
            row = connection.execute(
                """
                SELECT document_id, title, source_path, mime_type, content, metadata,
                       original_bytes, indexing_complete, logical_document_id,
                       version_number, is_active
                FROM documents WHERE document_id = %s
                """,
                (document_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "document_id": row[0],
            "title": row[1],
            "source_path": row[2],
            "mime_type": row[3],
            "content": row[4],
            "metadata": row[5],
            "original_bytes": bytes(row[6]),
            "indexing_complete": bool(row[7]),
            "logical_document_id": row[8],
            "version_number": int(row[9]),
            "is_active": bool(row[10]),
        }

    def get_children(
        self,
        child_ids: list[str],
        tenant_id: str,
    ) -> list[dict[str, Any]]:
        if not child_ids:
            return []
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                _CHILD_SELECT
                + " WHERE d.status = 'active' AND d.indexing_complete = TRUE"
                + " AND d.is_active = TRUE"
                + " AND d.tenant_id = %s"
                + " AND c.child_id = ANY(%s)",
                (tenant_id, child_ids),
            ).fetchall()
        children = [self._child_from_row(row) for row in rows]
        order = {child_id: index for index, child_id in enumerate(child_ids)}
        children.sort(key=lambda child: order[str(child["child_id"])])
        return children

    def list_children(self, tenant_id: str) -> list[dict[str, Any]]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                _CHILD_SELECT
                + " WHERE d.status = 'active' AND d.indexing_complete = TRUE"
                + " AND d.is_active = TRUE"
                + " AND c.metadata ->> 'tenant_id' = %s ORDER BY c.document_id, c.child_index",
                (tenant_id,),
            ).fetchall()
        return [self._child_from_row(row) for row in rows]

    def list_document_children(self, document_id: str) -> list[dict[str, Any]]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                _CHILD_SELECT
                + " WHERE d.status = 'active' AND d.indexing_complete = TRUE"
                + " AND d.is_active = TRUE"
                + " AND c.document_id = %s ORDER BY c.child_index",
                (document_id,),
            ).fetchall()
        return [self._child_from_row(row) for row in rows]

    def list_document_parents(self, document_id: str) -> list[dict[str, Any]]:
        self._ensure_schema()
        with self._pool.connection() as connection:
            rows = connection.execute(
                """
                SELECT p.parent_id, p.document_id, p.parent_index, p.text, p.metadata
                FROM parent_chunks p
                JOIN documents d ON d.document_id = p.document_id
                WHERE p.document_id = %s AND d.status = 'active'
                  AND d.indexing_complete = TRUE AND d.is_active = TRUE
                ORDER BY p.parent_index
                """,
                (document_id,),
            ).fetchall()
        return [
            {
                "parent_id": row[0],
                "document_id": row[1],
                "parent_index": int(row[2]),
                "text": row[3],
                "metadata": row[4] or {},
            }
            for row in rows
        ]

    def _ensure_schema(self) -> None:
        if self._schema_ready:
            return
        with self._schema_lock:
            if self._schema_ready:
                return
            if self._owns_pool and not self._pool_opened:
                self._pool.open(wait=False)
                self._pool_opened = True
            with self._pool.connection() as connection:
                connection.execute(
                    "SELECT pg_advisory_xact_lock(%s)",
                    (742193801,),
                )
                for statement in _SCHEMA.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                for statement in _MIGRATION.split(";"):
                    if statement.strip():
                        connection.execute(statement)
                self._backfill_content_hashes(connection)
                connection.execute(
                    f"""
                    CREATE UNIQUE INDEX IF NOT EXISTS {_CONTENT_HASH_INDEX}
                    ON documents (tenant_id, content_hash)
                    WHERE content_hash IS NOT NULL
                    """
                )
            self._schema_ready = True

    @staticmethod
    def _backfill_content_hashes(connection: Any) -> None:
        while True:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT document_id, tenant_id, original_bytes
                    FROM documents
                    WHERE NOT hash_checked
                    ORDER BY document_id
                    LIMIT 32
                    """
                )
                rows = cursor.fetchall()
            if not rows:
                return

            with connection.cursor() as cursor:
                for document_id, tenant_id, original_bytes in rows:
                    content_hash = hashlib.sha256(bytes(original_bytes)).hexdigest()
                    cursor.execute(
                        """
                        UPDATE documents AS target
                        SET content_hash = CASE
                                WHEN EXISTS (
                                    SELECT 1 FROM documents AS existing
                                    WHERE existing.tenant_id = %s
                                      AND existing.content_hash = %s
                                ) THEN NULL
                                ELSE %s
                            END,
                            hash_checked = TRUE
                        WHERE target.document_id = %s AND NOT target.hash_checked
                        """,
                        (tenant_id, content_hash, content_hash, document_id),
                    )

    @staticmethod
    def _child_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
        metadata = row[5] or {}
        parent_metadata = row[7] or {}
        return {
            "child_id": row[0],
            "chunk_id": row[0],
            "document_id": row[1],
            "parent_id": row[2],
            "chunk_index": row[3],
            "text": row[4],
            "metadata": metadata,
            "parent_text": row[6],
            "parent_metadata": parent_metadata,
            "heading_path": metadata.get("heading_path", []),
            "page_numbers": metadata.get("page_numbers", []),
            "source_spans": metadata.get("source_spans", []),
            "block_types": metadata.get("block_types", []),
        }


def original_document_bytes(path: str | Path) -> bytes:
    return Path(path).read_bytes()
