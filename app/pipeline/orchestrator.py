"""GraphRAG pipeline: plan -> retrieve (parallel) -> synthesise -> references."""

from __future__ import annotations

import logging
import time

from app.core.errors import AllSourcesFailedError
from app.pipeline.models import Answer, ContextItem, QueryPlan
from app.pipeline.planner import Planner, validate_plan
from app.pipeline.retriever import Retriever
from app.pipeline.synthesizer import Synthesizer
from app.sources.base import SourceRegistry

logger = logging.getLogger(__name__)

REFERENCES_HEADING = {"id": "Referensi", "en": "References"}
MAX_LABEL_CHARS = 120


def format_references(
    references: list[ContextItem], registry: SourceRegistry, language: str
) -> str:
    """The cited items as a reference list grouped by data source, in citation order."""
    if not references:
        return ""
    by_source: dict[str, list[ContextItem]] = {}
    for item in references:
        by_source.setdefault(item.source, []).append(item)
    lines = [f"**{REFERENCES_HEADING.get(language, 'References')}**"]
    for source, items in by_source.items():
        lines.append(f"{registry.display_name(source)}:")
        for item in items:
            label = " ".join((item.label or "").split())
            if len(label) > MAX_LABEL_CHARS:
                label = label[: MAX_LABEL_CHARS - 1].rstrip() + "…"
            lines.append(
                f"- [{item.ref_id}] {label} — {item.uri}"
                if label
                else f"- [{item.ref_id}] {item.uri}"
            )
    return "\n".join(lines)


OUT_OF_SCOPE = {
    "id": (
        "Maaf, pertanyaan tersebut berada di luar cakupan layanan ini. Layanan ini hanya "
        "menjawab pertanyaan tentang UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi."
    ),
    "en": (
        "Sorry, that question is outside the scope of this service. It only answers questions "
        "about Indonesian Law No. 27 of 2022 on Personal Data Protection (UU PDP)."
    ),
}


class GraphRAGPipeline:
    def __init__(
        self,
        *,
        planner: Planner,
        retriever: Retriever,
        synthesizer: Synthesizer,
        registry: SourceRegistry,
    ) -> None:
        self.planner = planner
        self.retriever = retriever
        self.synthesizer = synthesizer
        self.registry = registry

    async def run(self, question: str) -> Answer:
        started = time.perf_counter()
        plan = validate_plan(await self.planner.plan(question), question, self.registry.names())
        logger.info(
            "plan: intent=%s language=%s sources=%s",
            plan.intent,
            plan.language,
            [task.source for task in plan.tasks],
        )

        if plan.intent == "out_of_scope" or not plan.tasks:
            return self._answer(OUT_OF_SCOPE[plan.language], plan, [], [], started)

        results = await self.retriever.retrieve_all(plan)
        for result in results:
            logger.info(
                "source %s: %d item(s), error=%s, %d ms",
                result.source,
                len(result.items),
                result.error,
                result.elapsed_ms,
            )
        if all(result.error for result in results):
            raise AllSourcesFailedError({r.source: r.error or "" for r in results})

        text, cited, model = await self.synthesizer.answer(question, plan, results)
        by_id = {item.ref_id: item for result in results for item in result.items}
        references = [by_id[ref_id] for ref_id in cited if ref_id in by_id]
        reference_list = format_references(references, self.registry, plan.language)
        if reference_list:
            text = f"{text.rstrip()}\n\n{reference_list}"
        return self._answer(text, plan, results, references, started, model=model)

    @staticmethod
    def _answer(
        text: str,
        plan: QueryPlan,
        results: list,
        references: list[ContextItem],
        started: float,
        *,
        model: str | None = None,
    ) -> Answer:
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        logger.info("answer: %d reference(s), %d ms", len(references), elapsed_ms)
        return Answer(
            text=text,
            plan=plan,
            results=results,
            references=references,
            elapsed_ms=elapsed_ms,
            model=model,
        )
