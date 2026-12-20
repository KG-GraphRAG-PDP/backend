"""Request / response schemas for the public API (§1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.pipeline.models import Answer, Intent, Language


class QueryRequest(BaseModel):
    query: str = Field(
        min_length=3,
        description="Natural-language question about UU PDP (max PIPELINE__MAX_QUERY_CHARS).",
        examples=["Apa saja kewajiban Prosesor Data Pribadi?"],
    )
    include_rows: bool = Field(default=True, description="Include raw rows per source.")


class ReferenceOut(BaseModel):
    ref_id: str
    source: str
    uri: str
    label: str | None = None


class SourceOut(BaseModel):
    name: str
    sparql: str | None = None
    supporting_sparql: str | None = None
    row_count: int
    rows: list[dict[str, str]] = Field(default_factory=list)
    error: str | None = None
    warning: str | None = None
    elapsed_ms: int


class QueryResponse(BaseModel):
    answer: str
    intent: Intent
    language: Language
    references: list[ReferenceOut]
    sources: list[SourceOut]
    model: str
    elapsed_ms: int

    @classmethod
    def from_answer(cls, answer: Answer, *, model: str, include_rows: bool) -> QueryResponse:
        return cls(
            answer=answer.text,
            intent=answer.plan.intent,
            language=answer.plan.language,
            references=[
                ReferenceOut(ref_id=i.ref_id, source=i.source, uri=i.uri, label=i.label)
                for i in answer.references
            ],
            sources=[
                SourceOut(
                    name=r.source,
                    sparql=r.sparql,
                    supporting_sparql=r.supporting_sparql,
                    row_count=len(r.rows),
                    rows=r.rows if include_rows else [],
                    error=r.error,
                    warning=r.warning,
                    elapsed_ms=r.elapsed_ms,
                )
                for r in answer.results
            ],
            model=answer.model or model,
            elapsed_ms=answer.elapsed_ms,
        )


class ErrorResponse(BaseModel):
    error: str
    detail: str
    request_id: str


# -- entity explorer (EXPLORER_AND_KG_UPDATE.md §A) ----------------------------------------------


class EntitySummary(BaseModel):
    uri: str
    label: str | None = Field(description="rdfs:label or skos:prefLabel; null if unlabelled")
    types: list[str] = Field(description="Types stated in the data (no inference)")


class EntityPageOut(BaseModel):
    total: int = Field(description="Number of entities matching the filters")
    limit: int
    offset: int
    items: list[EntitySummary]


class ValueOut(BaseModel):
    type: Literal["uri", "literal", "bnode"]
    value: str
    lang: str | None = None
    datatype: str | None = None
    label: str | None = Field(
        default=None, description="For IRIs: the graph's label, else a prefixed name"
    )


class TypeOut(BaseModel):
    uri: str
    label: str | None = None


class PropertyValuesOut(BaseModel):
    property: str
    property_label: str | None = None
    values: list[ValueOut]


class SubjectOut(BaseModel):
    uri: str
    label: str | None = None


class IncomingGroupOut(BaseModel):
    property: str
    property_label: str | None = None
    subjects: list[SubjectOut]


class EntityDetailOut(BaseModel):
    uri: str
    label: str | None = None
    types: list[TypeOut]
    inferred: bool = Field(description="Whether triples derived by GraphDB reasoning are included")
    properties: list[PropertyValuesOut] = Field(description="Outgoing triples, by property")
    referenced_by: list[IncomingGroupOut] = Field(description="Incoming triples, by property")
    referenced_by_truncated: bool = Field(
        description="True when more than 500 incoming triples exist; only 500 are returned"
    )
