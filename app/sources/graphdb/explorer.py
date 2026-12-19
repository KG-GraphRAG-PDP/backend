"""Entity explorer over the UU PDP graph: a paginated entity list and one entity's details.

Fixed, parameterised SPARQL only (``explorer_queries.py``): no LLM, no Wikidata, no pipeline.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping, Sequence
from typing import Literal, TypeVar

from pydantic import BaseModel, Field

from app.sources.graphdb.explorer_queries import (
    INCOMING_CAP,
    ExplorerQueries,
    clean_search,
    compact_iri,
    resolve_identifier,
)
from app.sparql.client import AsyncSparqlClient
from app.sparql.results import Term

RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS_PREF_LABEL = "http://www.w3.org/2004/02/skos/core#prefLabel"

T = TypeVar("T")


# -- models ------------------------------------------------------------------------------------


class EntitySummary(BaseModel):
    uri: str
    label: str | None = None
    types: list[str] = Field(default_factory=list)


class EntityPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[EntitySummary]


class Value(BaseModel):
    type: Literal["uri", "literal", "bnode"]
    value: str
    lang: str | None = None
    datatype: str | None = None
    label: str | None = None


class TypeRef(BaseModel):
    uri: str
    label: str | None = None


class PropertyValues(BaseModel):
    property: str
    property_label: str | None = None
    values: list[Value]


class SubjectRef(BaseModel):
    uri: str
    label: str | None = None


class IncomingGroup(BaseModel):
    property: str
    property_label: str | None = None
    subjects: list[SubjectRef]


class EntityDetail(BaseModel):
    uri: str
    label: str | None = None
    types: list[TypeRef]
    inferred: bool
    properties: list[PropertyValues]
    referenced_by: list[IncomingGroup]
    referenced_by_truncated: bool


# -- row conversion ----------------------------------------------------------------------------


def _text(row: Mapping[str, Term], var: str) -> str | None:
    term = row.get(var)
    return term.value if term is not None else None


def _iri_label(iri: str, label: str | None) -> str | None:
    """The graph's label, else a prefixed-name fallback such as ``rdfs:label``."""
    return label if label else compact_iri(iri)


def build_page(
    rows: Sequence[Mapping[str, Term]], total: int, *, limit: int, offset: int
) -> EntityPage:
    items = []
    for row in rows:
        uri = _text(row, "entity")
        if uri is None:
            continue
        types = sorted(set((_text(row, "types") or "").split()))
        items.append(EntitySummary(uri=uri, label=_text(row, "label"), types=types))
    return EntityPage(total=total, limit=limit, offset=offset, items=items)


def _value(term: Term, label: str | None) -> Value:
    if term.type == "uri":
        return Value(type="uri", value=term.value, label=_iri_label(term.value, label))
    if term.type == "bnode":  # not expanded
        return Value(type="bnode", value=term.value)
    return Value(type="literal", value=term.value, lang=term.lang, datatype=term.datatype)


def build_detail(
    uri: str,
    out_rows: Sequence[Mapping[str, Term]],
    in_rows: Sequence[Mapping[str, Term]],
    *,
    inferred: bool,
) -> EntityDetail:
    """Group outgoing triples by property and incoming ones by property (capped at 500)."""
    properties: dict[str, PropertyValues] = {}
    labels: dict[str, list[str]] = {RDFS_LABEL: [], SKOS_PREF_LABEL: []}
    types: list[TypeRef] = []
    for row in out_rows:
        prop, obj = row.get("p"), row.get("o")
        if prop is None or obj is None:
            continue
        group = properties.get(prop.value)
        if group is None:
            group = properties[prop.value] = PropertyValues(
                property=prop.value,
                property_label=_iri_label(prop.value, _text(row, "pLabel")),
                values=[],
            )
        value = _value(obj, _text(row, "oLabel"))
        group.values.append(value)
        if prop.value in labels and obj.type == "literal":
            labels[prop.value].append(obj.value)
        elif prop.value == RDF_TYPE and obj.type == "uri":
            types.append(TypeRef(uri=obj.value, label=value.label))

    truncated = len(in_rows) > INCOMING_CAP
    incoming: dict[str, IncomingGroup] = {}
    for row in in_rows[:INCOMING_CAP]:
        subject, prop = row.get("s"), row.get("p")
        if subject is None or prop is None:
            continue
        group = incoming.get(prop.value)
        if group is None:
            group = incoming[prop.value] = IncomingGroup(
                property=prop.value,
                property_label=_iri_label(prop.value, _text(row, "pLabel")),
                subjects=[],
            )
        label = _text(row, "sLabel")
        if subject.type == "uri":
            group.subjects.append(
                SubjectRef(uri=subject.value, label=_iri_label(subject.value, label))
            )
        else:  # blank node subject: keep its id, no label
            group.subjects.append(SubjectRef(uri=f"_:{subject.value}", label=label))

    label = (labels[RDFS_LABEL] or labels[SKOS_PREF_LABEL] or [None])[0]
    return EntityDetail(
        uri=uri,
        label=label,
        types=types,
        inferred=inferred,
        properties=list(properties.values()),
        referenced_by=list(incoming.values()),
        referenced_by_truncated=truncated,
    )


async def _both(first: Awaitable[T], second: Awaitable[T]) -> tuple[T, T]:
    """Run two queries concurrently; if either fails, raise its error (after both finished)."""
    a, b = await asyncio.gather(first, second, return_exceptions=True)
    for outcome in (a, b):
        if isinstance(outcome, BaseException):
            raise outcome
    return a, b  # type: ignore[return-value]


# -- explorer ------------------------------------------------------------------------------------


class GraphDBExplorer:
    def __init__(self, client: AsyncSparqlClient, queries: ExplorerQueries | None = None) -> None:
        self.client = client
        self.queries = queries or ExplorerQueries()

    async def list_entities(
        self, q: str | None, type_: str | None, limit: int, offset: int
    ) -> EntityPage:
        """One page of entities plus the total for the same filters. Always ``infer=false``:
        ``types`` shows only types stated in the data."""
        search = clean_search(q)
        type_iri = resolve_identifier(type_) if type_ else None
        rows, count_rows = await _both(
            self.client.select(self.queries.list(search, type_iri, limit, offset), infer=False),
            self.client.select(self.queries.count(search, type_iri), infer=False),
        )
        total_text = _text(count_rows[0], "total") if count_rows else None
        total = int(total_text) if total_text and total_text.isdigit() else 0
        return build_page(rows, total, limit=limit, offset=offset)

    async def get_entity(self, uri: str, inferred: bool = False) -> EntityDetail | None:
        """Outgoing and incoming triples of one entity; None when the graph has neither."""
        iri = resolve_identifier(uri)
        out_rows, in_rows = await _both(
            self.client.select(self.queries.outgoing(iri), infer=inferred),
            self.client.select(self.queries.incoming(iri), infer=inferred),
        )
        if not out_rows and not in_rows:
            return None
        return build_detail(iri, out_rows, in_rows, inferred=inferred)
