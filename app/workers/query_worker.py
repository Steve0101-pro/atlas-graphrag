from __future__ import annotations

import logging
import threading
import time
import uuid
from typing import Any, Callable

from app.agents.workflow import run_agent
from app.core.config import settings
from app.core.observability import initialize_observability
from app.queue.query_controls import QueryRequestRateLimiter, QueryResponseCache
from app.queue.query_jobs import QueryJobQueue
from app.review.shadow_review import record_shadow_review


LOGGER = logging.getLogger(__name__)
QueryRunner = Callable[..., dict[str, Any]]


class QueryWorker:
    def __init__(
        self,
        queue: QueryJobQueue | None = None,
        runner: QueryRunner = run_agent,
        concurrency: int | None = None,
    ) -> None:
        self.queue = queue or QueryJobQueue()
        self.runner = runner
        self.concurrency = concurrency or settings.query_worker_concurrency

    def run_once(self, consumer: str | None = None, block_ms: int = 1000) -> bool:
        claimed = self.queue.claim(consumer or str(uuid.uuid4()), block_ms=block_ms)
        if claimed is None:
            return False

        message_id, job_id = claimed
        try:
            request = self.queue.get_request(job_id)
            if request is None:
                raise RuntimeError(f"Query job {job_id} has no stored request.")
            cache = QueryResponseCache(self.queue.client)
            try:
                cached_result = cache.get(
                    request["query"],
                    tenant_id=request["tenant_id"],
                    top_k=request["top_k"],
                    include_graph=request["include_graph"],
                )
            except Exception:
                LOGGER.exception("Could not read the cache for query job %s.", job_id)
                cached_result = None

            if cached_result is not None:
                cached_result["query"] = request["query"]
                cached_result["cache"] = "hit"
                record_shadow_review(
                    request_id=job_id,
                    tenant_id=request.get("tenant_id", "default"),
                    query=request["query"],
                    results=cached_result.get("results", []),
                    contexts=cached_result.get("contexts", []),
                    answer=cached_result.get("answer", ""),
                    citations=cached_result.get("citations", []),
                )
                self.queue.complete(message_id, job_id, cached_result)
                return True

            QueryRequestRateLimiter(self.queue.client).wait_for_slot()
            state = self.runner(
                request["query"],
                top_k=request["top_k"],
                include_graph=request["include_graph"],
                tenant_id=request["tenant_id"],
            )
            result = {
                "query": request["query"],
                "results": state["results"],
                "contexts": state["contexts"],
                "answer": state["answer"],
                "citations": state["citations"],
                "needs_review": state["needs_review"],
            }
            record_shadow_review(
                request_id=job_id,
                tenant_id=request.get("tenant_id", "default"),
                query=request["query"],
                results=state["results"],
                contexts=state["contexts"],
                answer=state["answer"],
                citations=state["citations"],
            )
            try:
                cache.set(
                    request["query"],
                    tenant_id=request["tenant_id"],
                    top_k=request["top_k"],
                    include_graph=request["include_graph"],
                    response=result,
                )
            except Exception:
                LOGGER.exception("Could not cache the result for query job %s.", job_id)
            self.queue.complete(message_id, job_id, result)
        except Exception:
            LOGGER.exception("Query job %s failed.", job_id)
            self.queue.fail(message_id, job_id)
        return True

    def run_forever(self) -> None:
        consumers = [
            threading.Thread(
                target=self._consume,
                args=(f"{uuid.uuid4()}-{index}",),
                name=f"query-worker-{index}",
                daemon=True,
            )
            for index in range(self.concurrency)
        ]
        for consumer in consumers:
            consumer.start()
        for consumer in consumers:
            consumer.join()

    def _consume(self, consumer: str) -> None:
        LOGGER.info("Query worker consumer %s started.", consumer)
        while True:
            try:
                self.run_once(consumer)
            except Exception:
                LOGGER.exception("Query queue consumer %s failed.", consumer)
                time.sleep(2)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    initialize_observability()
    QueryWorker().run_forever()


if __name__ == "__main__":
    main()
