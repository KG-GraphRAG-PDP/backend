"""Data passed between pipeline steps (§6)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "norm_lookup",
    "definition",
    "sanction",
    "provision_text",
    "data_category",
    "document_metadata",
    "mixed",
    "out_of_scope",
]
Language = Literal["id", "en"]


class SourceTask(BaseModel):
    source: str
    sub_question: str


class QueryPlan(BaseModel):
    intent: Intent
    language: Language
    tasks: list[SourceTask] = Field(default_factory=list)


class ContextItem(BaseModel):
    ref_id: str = ""  # assigned by the Retriever (G1, G2, ...)
    source: str
    uri: str
    label: str | None = None
    text: str
    data: dict[str, str] = Field(default_factory=dict)


class SourceResult(BaseModel):
    source: str
    sparql: str | None = None
    supporting_sparql: str | None = None
    items: list[ContextItem] = Field(default_factory=list)
    rows: list[dict[str, str]] = Field(default_factory=list)
    error: str | None = None
    # Set when the source answered, but with a caveat (e.g. Wikidata served a stale cached card).
    warning: str | None = None
    elapsed_ms: int = 0
    fix_attempts: int = 0  # LLM repair rounds used (GraphDB text-to-SPARQL)


class Answer(BaseModel):
    text: str
    plan: QueryPlan
    results: list[SourceResult]
    references: list[ContextItem]  # cited items only, in citation order
    elapsed_ms: int
    model: str | None = None
