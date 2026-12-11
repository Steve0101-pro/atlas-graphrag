from __future__ import annotations

import logging
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.observability import initialize_observability
from app.db.pinecone_child_index import PineconeChildIndex
from app.db.repositories.graph_repository import GraphRepository
from app.db.repositories.postgres_repository import PostgresRepository
from app.ingestion.pipeline import IngestionPipeline


LOGGER = logging.getLogger(__name__)
_LEASE_SECONDS = 300
_HEARTBEAT_SECONDS = 30
_MAX_RETRY_DELAY_SECONDS = 300


class IngestionWorker:
    def __init__(
        self,
        repository: PostgresRepository | None = None,
        pipeline: IngestionPipeline | None = None,
        worker_id: str | None = None,
        poll_interval_seconds: float = 2,
        primary_index: PineconeChildIndex | None = None,
        fallback_index: PineconeChildIndex | None = None,
        graph_repository: GraphRepository | None = None,
    ) -> None:
        self.repository = repository or PostgresRepository()
        self.pipeline = pipeline or IngestionPipeline()
        self.worker_id = worker_id or str(uuid.uuid4())
        self.poll_interval_seconds = poll_interval_seconds
        self._primary_index = primary_index
        self._fallback_index = fallback_index
        self._graph_repository = graph_repository

    def run_once(self) -> bool:
        self.repository.recover_expired_ingestion_jobs(_LEASE_SECONDS)
        job = self.repository.claim_next_ingestion_job(self.worker_id)
        if job is None:
            return False
        self._process_job(job)
        return True

    def run_forever(self) -> None:
        LOGGER.info("Ingestion worker %s is polling PostgreSQL for jobs.", self.worker_id)
        while True:
            try:
                claimed = self.run_once()
            except Exception:
                LOGGER.exception("Ingestion worker loop failed.")
                claimed = False
            if not claimed:
                time.sleep(self.poll_interval_seconds)

    def _process_job(self, job: dict[str, Any]) -> None:
        stop_heartbeat = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat,
            args=(job["job_id"], stop_heartbeat),
            daemon=True,
        )
        heartbeat.start()
        try:
            if job["job_type"] == "delete":
                document_id = str(job.get("document_id") or "")
                if not document_id:
                    raise RuntimeError("The document deletion job has no document ID.")
                tenant_id = str((job.get("metadata") or {}).get("tenant_id") or "default")
                self._delete_document(document_id, tenant_id)
            elif job["job_type"] == "reindex":
                source_filename = Path(str(job["source_filename"]).replace("\\", "/")).name
                if not source_filename:
                    source_filename = "upload.txt"
                metadata = dict(job.get("metadata") or {})
                metadata.setdefault("original_filename", source_filename)
                target_version_id = job.get("target_version_id")
                version_number = job.get("version_number")
                logical_document_id = job.get("document_id")
                if not target_version_id or not logical_document_id or version_number is None:
                    raise RuntimeError("The document re-index job is missing its version details.")
                with tempfile.TemporaryDirectory(prefix="agentic-graphrag-") as temp_dir:
                    source_path = Path(temp_dir) / source_filename
                    source_path.write_bytes(bytes(job["source_bytes"]))
                    result = self.pipeline.run_reindex(
                        source_path,
                        metadata=metadata,
                        logical_document_id=str(logical_document_id),
                        target_version_id=str(target_version_id),
                        version_number=int(version_number),
                    )
                document_id = result.get("document_id")
                if not document_id:
                    raise RuntimeError("The re-index pipeline returned no document ID.")
            else:
                source_filename = Path(str(job["source_filename"]).replace("\\", "/")).name
                if not source_filename:
                    source_filename = "upload.txt"
                metadata = dict(job.get("metadata") or {})
                metadata.setdefault("original_filename", source_filename)
                with tempfile.TemporaryDirectory(prefix="agentic-graphrag-") as temp_dir:
                    source_path = Path(temp_dir) / source_filename
                    source_path.write_bytes(bytes(job["source_bytes"]))
                    result = self.pipeline.run(source_path, metadata=metadata)
                document_id = result.get("document_id")
                if not document_id:
                    raise RuntimeError("The ingestion pipeline returned no document ID.")
            self.repository.complete_ingestion_job(
                job["job_id"],
                self.worker_id,
                str(document_id),
            )
            LOGGER.info(
                "Ingestion job %s completed for document %s.",
                job["job_id"],
                document_id,
            )
        except Exception as exc:
            attempt_count = int(job["attempt_count"])
            retry_delay = min(2**attempt_count, _MAX_RETRY_DELAY_SECONDS)
            LOGGER.exception(
                "Ingestion job %s failed on attempt %s of %s.",
                job["job_id"],
                attempt_count,
                job["max_attempts"],
            )
            try:
                self.repository.fail_ingestion_job(
                    job["job_id"],
                    self.worker_id,
                    f"{type(exc).__name__}: {exc}",
                    retry_delay,
                )
            except Exception:
                LOGGER.exception(
                    "Could not persist the failure for ingestion job %s.",
                    job["job_id"],
                )
                raise
        finally:
            stop_heartbeat.set()
            heartbeat.join(timeout=_HEARTBEAT_SECONDS + 1)

    def _delete_document(self, document_id: str, tenant_id: str) -> None:
        self._primary().delete_document_vectors(document_id)
        if settings.pinecone_fallback_index_name:
            self._fallback().delete_document_vectors(document_id)
        self._graph().delete_document_graph(document_id)
        self.repository.delete_document(document_id, tenant_id)

    def _primary(self) -> PineconeChildIndex:
        if self._primary_index is None:
            self._primary_index = PineconeChildIndex()
        return self._primary_index

    def _fallback(self) -> PineconeChildIndex:
        if self._fallback_index is None:
            if not settings.pinecone_fallback_index_name:
                raise RuntimeError("PINECONE_FALLBACK_INDEX_NAME is required for deletion.")
            self._fallback_index = PineconeChildIndex(
                index_name=settings.pinecone_fallback_index_name,
                dimension=settings.pinecone_fallback_dimension,
            )
        return self._fallback_index

    def _graph(self) -> GraphRepository:
        if self._graph_repository is None:
            self._graph_repository = GraphRepository()
        return self._graph_repository

    def _heartbeat(self, job_id: str, stop_event: threading.Event) -> None:
        while not stop_event.wait(_HEARTBEAT_SECONDS):
            try:
                self.repository.heartbeat_ingestion_job(job_id, self.worker_id)
            except Exception:
                LOGGER.exception("Could not renew the lease for ingestion job %s.", job_id)
                return


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    initialize_observability()
    IngestionWorker().run_forever()


if __name__ == "__main__":
    main()
