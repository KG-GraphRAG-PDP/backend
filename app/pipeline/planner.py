"""Planning step: intent detection and source routing (§2).

``LLMPlanner`` makes one Gemini call with structured output (``QueryPlan``). When the model
answers with something unusable, it falls back to one GraphDB task with the original question;
``validate_plan`` then drops unknown sources. ``GraphDBOnlyPlanner`` (no LLM) is kept for
tests and as the simplest possible planner.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Protocol

from langchain_core.language_models import BaseChatModel

from app.llm.gemini import ainvoke_structured
from app.llm.prompts import PLANNER_PROMPT
from app.pipeline.models import Language, QueryPlan, SourceTask

logger = logging.getLogger(__name__)

FALLBACK_SOURCE = "graphdb"


class Planner(Protocol):
    async def plan(self, question: str) -> QueryPlan: ...


_ID_WORDS = {
    "apa",
    "apakah",
    "siapa",
    "bagaimana",
    "berapa",
    "kapan",
    "mengapa",
    "yang",
    "dan",
    "atau",
    "dengan",
    "untuk",
    "dalam",
    "dari",
    "pada",
    "bagi",
    "saja",
    "tentang",
    "adalah",
    "jika",
    "itu",
    "ini",
    "tidak",
    "wajib",
    "boleh",
    "hak",
    "kewajiban",
    "sanksi",
    "dimaksud",
}
_EN_WORDS = {
    "what",
    "which",
    "who",
    "how",
    "when",
    "why",
    "does",
    "do",
    "is",
    "are",
    "the",
    "a",
    "an",
    "of",
    "for",
    "and",
    "or",
    "to",
    "in",
    "on",
    "with",
    "must",
    "can",
    "rights",
    "obligations",
    "sanctions",
    "law",
    "data",
    "personal",
    "controller",
    "processor",
}
_WORD_RE = re.compile(r"[a-zA-Z]+")


def detect_language(question: str) -> Language:
    """Cheap id/en guess from function words; ties go to Indonesian (the law's language)."""
    words = [w.lower() for w in _WORD_RE.findall(question)]
    id_score = sum(w in _ID_WORDS for w in words)
    en_score = sum(w in _EN_WORDS for w in words)
    return "en" if en_score > id_score else "id"


class GraphDBOnlyPlanner:
    """Minimal planner: one GraphDB task with the original question."""

    async def plan(self, question: str) -> QueryPlan:
        return fallback_plan(question)


def fallback_plan(question: str) -> QueryPlan:
    return QueryPlan(
        intent="norm_lookup",
        language=detect_language(question),
        tasks=[SourceTask(source=FALLBACK_SOURCE, sub_question=question)],
    )


class LLMPlanner:
    """Gemini planner: intent, language and one sub-question per needed source in one call."""

    def __init__(self, llm: BaseChatModel, *, sources: str, timeout_s: float | None = 60.0) -> None:
        self.llm = llm
        self.sources = sources  # SourceRegistry.descriptions()
        self.timeout_s = timeout_s

    async def plan(self, question: str) -> QueryPlan:
        messages = PLANNER_PROMPT.format_messages(sources=self.sources, question=question)
        plan, problem = await ainvoke_structured(
            self.llm, QueryPlan, messages, purpose="planning", timeout_s=self.timeout_s
        )
        if plan is None:
            logger.warning("planner output unusable (%s); falling back to graphdb", problem)
            return fallback_plan(question)
        return plan


def validate_plan(plan: QueryPlan, question: str, sources: Iterable[str]) -> QueryPlan:
    """Drop tasks for unknown sources; fall back to one GraphDB task when nothing is left."""
    known = set(sources)
    if plan.intent == "out_of_scope":
        return plan.model_copy(update={"tasks": []})
    tasks: list[SourceTask] = []
    for task in plan.tasks:
        # One task per source: a second one would only repeat that source's work.
        if task.source in known and task.sub_question.strip():
            if all(t.source != task.source for t in tasks):
                tasks.append(task)
    dropped = len(plan.tasks) - len(tasks)
    if dropped:
        logger.warning(
            "plan: dropped %d task(s) for unknown or repeated sources or empty questions", dropped
        )
    if not tasks and FALLBACK_SOURCE in known:
        tasks = [SourceTask(source=FALLBACK_SOURCE, sub_question=question)]
    return plan.model_copy(update={"tasks": tasks})
