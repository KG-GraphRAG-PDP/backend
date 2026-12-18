"""Planning step.

Step 2 (§12) uses ``GraphDBOnlyPlanner``: every question goes to GraphDB unchanged, with no
LLM call. The Gemini planner with intent detection and source routing replaces it in step 5;
``validate_plan`` is already the shared safety net for both.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Protocol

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
        return QueryPlan(
            # Placeholder until the LLM planner (step 5) classifies questions.
            intent="norm_lookup",
            language=detect_language(question),
            tasks=[SourceTask(source=FALLBACK_SOURCE, sub_question=question)],
        )


def validate_plan(plan: QueryPlan, question: str, sources: Iterable[str]) -> QueryPlan:
    """Drop tasks for unknown sources; fall back to one GraphDB task when nothing is left."""
    known = set(sources)
    if plan.intent == "out_of_scope":
        return plan.model_copy(update={"tasks": []})
    tasks = [task for task in plan.tasks if task.source in known and task.sub_question.strip()]
    dropped = len(plan.tasks) - len(tasks)
    if dropped:
        logger.warning("plan: dropped %d task(s) for unknown sources or empty questions", dropped)
    if not tasks and FALLBACK_SOURCE in known:
        tasks = [SourceTask(source=FALLBACK_SOURCE, sub_question=question)]
    return plan.model_copy(update={"tasks": tasks})
