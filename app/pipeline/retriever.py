"""Retrieval step: run every planned task in parallel with a per-task timeout."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict

from app.pipeline.models import QueryPlan, SourceResult, SourceTask
from app.sources.base import SourceRegistry

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, registry: SourceRegistry, *, timeout_s: float = 45.0) -> None:
        self.registry = registry
        self.timeout_s = timeout_s

    async def retrieve_all(self, plan: QueryPlan) -> list[SourceResult]:
        outcomes = await asyncio.gather(
            *(self._retrieve_one(task) for task in plan.tasks), return_exceptions=True
        )
        results: list[SourceResult] = []
        for task, outcome in zip(plan.tasks, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):  # e.g. CancelledError: don't swallow
                    raise outcome
                logger.error("source %s crashed", task.source, exc_info=outcome)
                outcome = SourceResult(
                    source=task.source, error=f"{type(outcome).__name__}: {outcome}"
                )
            results.append(outcome)
        self._assign_ref_ids(results)
        return results

    async def _retrieve_one(self, task: SourceTask) -> SourceResult:
        source = self.registry.get(task.source)
        started = time.perf_counter()
        try:
            result = await asyncio.wait_for(source.retrieve(task), timeout=self.timeout_s)
        except TimeoutError:
            return SourceResult(
                source=task.source,
                error=f"timed out after {self.timeout_s:g}s",
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
        result.source = task.source
        return result

    def _assign_ref_ids(self, results: list[SourceResult]) -> None:
        """Number items per source in order: G1..Gn, W1..Wn."""
        counters: dict[str, int] = defaultdict(int)
        for result in results:
            prefix = self.registry.get(result.source).ref_prefix
            for item in result.items:
                counters[prefix] += 1
                item.ref_id = f"{prefix}{counters[prefix]}"
                item.source = result.source
