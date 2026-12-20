"""Synthesis step: one Gemini call over all retrieved context, with citations."""

from __future__ import annotations

import re

from app.llm.gemini import ChatModel, ainvoke_text_with_model
from app.llm.prompts import SYNTHESIZER_PROMPT
from app.pipeline.models import QueryPlan, SourceResult

REF_ID = r"[A-Z]\d+"
# "[G1]" or a group such as "[G1, G2]" / "[G1; W3]" (models sometimes merge citations).
CITATION_RE = re.compile(rf"\[\s*({REF_ID}(?:\s*[,;]\s*{REF_ID})*)\s*\]")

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
    """Remove unknown ids from ``[X9]`` / ``[X1, X2]`` markers; return the text and the known
    ids in first-cited order."""
    cited: list[str] = []
    removed = False

    def keep_known(match: re.Match[str]) -> str:
        nonlocal removed
        ids = re.findall(REF_ID, match.group(1))
        kept = [ref_id for ref_id in ids if ref_id in known]
        if len(kept) < len(ids):
            removed = True
        for ref_id in kept:
            if ref_id not in cited:
                cited.append(ref_id)
        if not kept:
            return ""
        return match.group(0) if len(kept) == len(ids) else f"[{', '.join(kept)}]"

    cleaned = CITATION_RE.sub(keep_known, text)
    if removed:  # tidy the spaces left behind
        cleaned = re.sub(r"(?<![ \t])[ \t]+(?=[.,;:])", "", cleaned)  # "text [X9]." -> "text."
        cleaned = re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", cleaned)  # inner gaps, not indents
    return cleaned, cited


class Synthesizer:
    def __init__(self, llm: ChatModel, *, timeout_s: float | None = 60.0) -> None:
        self.llm = llm
        self.timeout_s = timeout_s  # whole call incl. client retries

    async def answer(
        self, question: str, plan: QueryPlan, results: list[SourceResult]
    ) -> tuple[str, list[str], str | None]:
        known = {item.ref_id for result in results for item in result.items}
        if not known:
            # Empty results are not an error; no LLM call needed to say so.
            return NOT_FOUND[plan.language], [], None
        messages = SYNTHESIZER_PROMPT.format_messages(
            question=question,
            language=plan.language,
            context=format_context(results),
            source_notes=format_source_notes(results),
        )
        text, model = await ainvoke_text_with_model(
            self.llm, messages, purpose="answer synthesis", timeout_s=self.timeout_s
        )
        cleaned, cited = extract_citations(text, known)
        return cleaned, cited, model
