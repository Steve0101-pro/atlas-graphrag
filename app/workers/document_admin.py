from __future__ import annotations

import argparse
import getpass
import json

from app.db.repositories.postgres_repository import PostgresRepository
from app.workers.reconciliation import StoreReconciler


def _delete_document(document_id: str, tenant_id: str) -> None:
    job = PostgresRepository().request_document_deletion(document_id, tenant_id)
    if job is None:
        raise RuntimeError(
            f"Active document '{document_id}' was not found for tenant '{tenant_id}'."
        )
    print(json.dumps({"job_id": job["job_id"], "status": job["status"]}))


def _retry_deletion(job_id: str) -> None:
    job = PostgresRepository().retry_document_deletion_job(job_id)
    if job is None:
        raise RuntimeError(f"Failed document deletion job '{job_id}' was not found.")
    print(json.dumps({"job_id": job["job_id"], "status": job["status"]}))


def _reconcile() -> None:
    report = StoreReconciler().run()
    print(json.dumps(report, indent=2))


def _reconcile_graph(document_id: str | None) -> None:
    report = StoreReconciler().reconcile_graph_identities(document_id)
    print(json.dumps(report, indent=2))


def _repair_document(document_id: str, confirm: bool) -> None:
    report = StoreReconciler().repair(document_id, confirmed=confirm)
    print(json.dumps(report, indent=2))

def _scan_orphan_vectors(index_name: str, prefix: str | None) -> None:
    report = StoreReconciler().scan_orphan_vectors(
        index_name=index_name,
        prefix=prefix,
    )
    print(json.dumps(report, indent=2))


def _delete_orphan_vector(
    index_name: str,
    vector_id: str,
    confirm: bool,
) -> None:
    reconciler = StoreReconciler()
    if not confirm:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "classification": reconciler.inspect_orphan_vector(
                        index_name,
                        vector_id,
                    ),
                    "deletion_performed": False,
                },
                indent=2,
            )
        )
        return
    result = reconciler.delete_orphan_vector(
        index_name,
        vector_id,
        requested_by=getpass.getuser(),
        confirmed=True,
    )
    print(json.dumps(result, indent=2))


def _retry_orphan_vector_cleanup(job_id: str) -> None:
    result = StoreReconciler().process_orphan_vector_cleanup_job(
        job_id,
        confirmed=True,
    )
    print(json.dumps(result, indent=2))


def _reindex_document(document_id: str, tenant_id: str) -> None:
    job = PostgresRepository().request_document_reindex(document_id, tenant_id)
    if job is None:
        raise RuntimeError(
            f"Active completed document '{document_id}' was not found for tenant '{tenant_id}'."
        )
    print(json.dumps({"job_id": job["job_id"], "status": job["status"]}))


def _retry_reindex(job_id: str) -> None:
    job = PostgresRepository().retry_document_reindex_job(job_id)
    if job is None:
        raise RuntimeError(
            f"Failed document re-index job '{job_id}' was not found, "
            "or its logical document is no longer active."
        )
    print(json.dumps({"job_id": job["job_id"], "status": job["status"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Operator tools for document storage.")
    commands = parser.add_subparsers(dest="command", required=True)
    delete_parser = commands.add_parser("delete", help="Queue a document deletion.")
    delete_parser.add_argument("--document-id", required=True)
    delete_parser.add_argument("--tenant-id", default="default")
    retry_parser = commands.add_parser("retry-delete", help="Retry a failed deletion job.")
    retry_parser.add_argument("--job-id", required=True)
    reindex_parser = commands.add_parser("reindex", help="Queue a staged document re-index.")
    reindex_parser.add_argument("--document-id", required=True)
    reindex_parser.add_argument("--tenant-id", default="default")
    retry_reindex_parser = commands.add_parser(
        "retry-reindex",
        help="Retry a failed staged re-index job.",
    )
    retry_reindex_parser.add_argument("--job-id", required=True)
    commands.add_parser("reconcile", help="Report cross-store inconsistencies.")
    graph_reconcile_parser = commands.add_parser(
        "reconcile-graph",
        help="Compare FalkorDB graph identities with PostgreSQL; read-only.",
    )
    graph_reconcile_parser.add_argument(
        "--document-id",
        help="Limit the identity check to one active document.",
    )
    repair_parser = commands.add_parser(
        "repair",
        help="Preview a repair; pass --confirm to rebuild missing copies.",
    )
    repair_parser.add_argument("--document-id", required=True)
    repair_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Apply planned Pinecone upserts and/or the full graph rebuild.",
    )
    orphan_parser = commands.add_parser(
        "orphan-vectors",
        help="Scan Pinecone vectors and verify orphan candidates against PostgreSQL.",
    )
    orphan_parser.add_argument(
        "--index",
        choices=("all", "primary", "fallback"),
        default="all",
    )
    orphan_parser.add_argument(
        "--prefix",
        help="Restrict the scan to vector IDs with this prefix.",
    )
    delete_orphan_parser = commands.add_parser(
        "delete-orphan-vector",
        help="Dry-run one vector deletion; pass --confirm to queue and delete it.",
    )
    delete_orphan_parser.add_argument(
        "--index",
        choices=("primary", "fallback"),
        required=True,
    )
    delete_orphan_parser.add_argument("--vector-id", required=True)
    delete_orphan_parser.add_argument(
        "--confirm",
        action="store_true",
        help="Confirm deletion after fresh PostgreSQL verification.",
    )
    retry_orphan_parser = commands.add_parser(
        "retry-orphan-vector",
        help="Retry a failed verified orphan-vector deletion.",
    )
    retry_orphan_parser.add_argument("--job-id", required=True)
    retry_orphan_parser.add_argument(
        "--confirm",
        action="store_true",
        required=True,
        help="Confirm the retry; PostgreSQL is checked again before deletion.",
    )
    args = parser.parse_args()

    if args.command == "delete":
        _delete_document(args.document_id, args.tenant_id)
    elif args.command == "retry-delete":
        _retry_deletion(args.job_id)
    elif args.command == "reindex":
        _reindex_document(args.document_id, args.tenant_id)
    elif args.command == "retry-reindex":
        _retry_reindex(args.job_id)
    elif args.command == "repair":
        _repair_document(args.document_id, args.confirm)
    elif args.command == "reconcile-graph":
        _reconcile_graph(args.document_id)
    elif args.command == "orphan-vectors":
        _scan_orphan_vectors(args.index, args.prefix)
    elif args.command == "delete-orphan-vector":
        _delete_orphan_vector(args.index, args.vector_id, args.confirm)
    elif args.command == "retry-orphan-vector":
        _retry_orphan_vector_cleanup(args.job_id)
    else:
        _reconcile()


if __name__ == "__main__":
    main()
