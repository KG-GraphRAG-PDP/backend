"""Synthesis step: one Gemini call over all retrieved context, with citations."""

from __future__ import annotations

import re

from langchain_core.language_models import BaseChatModel

from app.llm.gemini import ainvoke_text
from app.llm.prompts import SYNTHESIZER_PROMPT
from app.pipeline.models import QueryPlan, SourceResult

CITATION_RE = re.compile(r"\[([A-Z]\d+)\]")

NOT_FOUND = {
    "id": (
        "Informasi yang relevan untuk pertanyaan ini tidak ditemukan dalam knowledge graph "
        "UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi."
    ),
    "en": (
        "No relevant information for this question was found in the knowledge graph of "
        "Law No. 27 of 2022 on Personal Data Protection."
    ),
}


def format_context(results: list[SourceResult]) -> str:
    blocks: list[str] = []
    for result in results:
        if not result.items:
            continue
        lines = [f"### Source: {result.source}"]
        for item in result.items:
            header = f"[{item.ref_id}] <{item.uri}>"
            if item.label:
                header += f" {item.label}"
            lines.append(f"{header}\n{item.text}")
        blocks.append("\n\n".join(lines))
    return "\n\n".join(blocks)


def format_source_notes(results: list[SourceResult]) -> str:
    notes = []
    for result in results:
        if result.error:
            notes.append(f"{result.source}: unavailable — {result.error}")
        elif not result.items:
            notes.append(f"{result.source}: query ran but returned no results")
        else:
            notes.append(f"{result.source}: {len(result.items)} item(s)")
    return "\n".join(notes) or "none"


def extract_citations(text: str, known: set[str]) -> tuple[str, list[str]]:
    """Remove unknown ``[X9]`` markers; return the text and known ids in first-cited order."""
    cited: list[str] = []

    def keep_known(match: re.Match[str]) -> str:
        ref_id = match.group(1)
        if ref_id not in known:
            return ""
        if ref_id not in cited:
            cited.append(ref_id)
        return match.group(0)

    cleaned = CITATION_RE.sub(keep_known, text)
    if len(cited) < len(set(CITATION_RE.findall(text))):  # something was removed: tidy spaces
        cleaned = re.sub(r"(?<![ \t])[ \t]+(?=[.,;:])", "", cleaned)  # "text [X9]." -> "text."
        cleaned = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", cleaned)  # inner gaps, not indents
    return cleaned, cited


class Synthesizer:
    def __init__(self, llm: BaseChatModel, *, timeout_s: float | None = 60.0) -> None:
        self.llm = llm
        self.timeout_s = timeout_s  # whole call incl. client retries

    async def answer(
        self, question: str, plan: QueryPlan, results: list[SourceResult]
    ) -> tuple[str, list[str]]:
        known = {item.ref_id for result in results for item in result.items}
        if not known:
            # Empty results are not an error; no LLM call needed to say so.
            return NOT_FOUND[plan.language], []
        messages = SYNTHESIZER_PROMPT.format_messages(
            question=question,
            language=plan.language,
            context=format_context(results),
            source_notes=format_source_notes(results),
        )
        text = await ainvoke_text(
            self.llm, messages, purpose="answer synthesis", timeout_s=self.timeout_s
        )
        return extract_citations(text, known)
