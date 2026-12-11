from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.core.auth import AuthenticatedPrincipal, require_permissions
from app.core.config import settings
from app.db.repositories.postgres_repository import PostgresRepository

router = APIRouter(prefix="/documents", tags=["documents"])


@lru_cache(maxsize=1)
def _repository() -> PostgresRepository:
    return PostgresRepository()


@router.post("/upload", status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    file: UploadFile = File(...),
    principal: AuthenticatedPrincipal = Depends(
        require_permissions("documents:upload")
    ),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A file must be supplied.")

    filename = Path(file.filename.replace("\\", "/")).name
    if not Path(filename).suffix:
        filename = f"{filename}.txt"
    max_upload_bytes = settings.max_upload_size_mib * 1024 * 1024
    source_bytes = await file.read(max_upload_bytes + 1)
    if len(source_bytes) > max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                "The uploaded file exceeds the configured maximum size of "
                f"{settings.max_upload_size_mib} MiB."
            ),
        )
    if not source_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    job = _repository().enqueue_ingestion_job(
        filename,
        source_bytes,
        metadata={
            "original_filename": filename,
            "tenant_id": principal.tenant_id,
        },
    )
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "status_url": f"/documents/jobs/{job['job_id']}",
    }


@router.get("/jobs/{job_id}")
def get_ingestion_job(
    job_id: str,
    principal: AuthenticatedPrincipal = Depends(
        require_permissions("documents:read")
    ),
) -> dict:
    job = _repository().get_ingestion_job(job_id, tenant_id=principal.tenant_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Ingestion job not found.")
    return _public_job(job)


@router.post("/jobs/{job_id}/retry", status_code=status.HTTP_202_ACCEPTED)
def retry_ingestion_job(
    job_id: str,
    principal: AuthenticatedPrincipal = Depends(
        require_permissions("documents:retry")
    ),
) -> dict:
    repository = _repository()
    job = repository.retry_ingestion_job(job_id, tenant_id=principal.tenant_id)
    if job is None:
        if repository.get_ingestion_job(job_id, tenant_id=principal.tenant_id) is None:
            raise HTTPException(status_code=404, detail="Ingestion job not found.")
        raise HTTPException(
            status_code=409,
            detail="Only failed ingestion jobs can be retried.",
        )
    return _public_job(job)


def _public_job(job: dict) -> dict:
    return {
        "job_id": job["job_id"],
        "status": job["status"],
        "attempt_count": job["attempt_count"],
        "max_attempts": job["max_attempts"],
        "next_attempt_at": job["available_at"] if job["status"] == "pending" else None,
        "document_id": job["document_id"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
    }
