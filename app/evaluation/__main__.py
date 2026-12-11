from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.evaluation.live_retrieval import retrieve_evaluation_cases
from app.evaluation.retrieval_metrics import evaluate_retrieval_cases


_DEFAULT_DATASET = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "evaluation"
    / "synthetic_retrieval_cases.json"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate document rankings and citation provenance."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=_DEFAULT_DATASET,
        help="Path to a JSON evaluation dataset.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help=(
            "Run each query through live configured retrieval; uses NVIDIA "
            "embeddings/reranking and the configured stores."
        ),
    )
    parser.add_argument(
        "--tenant-id",
        help="Tenant whose documents should be searched; required with --live.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Maximum retrieved results per query in live mode (1-50; default 10).",
    )
    parser.add_argument(
        "--exclude-graph",
        action="store_true",
        help="Exclude graph search in live mode.",
    )
    args = parser.parse_args()

    dataset: dict[str, Any] = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = dataset.get("cases")
    if not isinstance(cases, list):
        raise ValueError("Evaluation dataset must contain a cases list.")

    mode = "fixture"
    if args.live:
        if not args.tenant_id:
            parser.error("--tenant-id is required with --live.")
        if not 1 <= args.top_k <= 50:
            parser.error("--top-k must be between 1 and 50.")
        from app.retrieval.service import retrieve_documents, service

        try:
            cases = retrieve_evaluation_cases(
                cases,
                retrieve_documents,
                tenant_id=args.tenant_id,
                top_k=args.top_k,
                include_graph=not args.exclude_graph,
            )
            report = evaluate_retrieval_cases(cases)
        finally:
            service.close()
        mode = "live_retrieval"
    else:
        report = evaluate_retrieval_cases(cases)

    print(
        json.dumps(
            {
                "dataset_name": dataset.get("dataset_name", args.dataset.stem),
                "mode": mode,
                **report,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
