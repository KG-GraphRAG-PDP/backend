"""SPARQL 1.1 Query Results JSON -> Python rows."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

TermType = Literal["uri", "literal", "bnode"]


@dataclass(frozen=True)
class Term:
    value: str
    type: TermType
    lang: str | None = None
    datatype: str | None = None


def _parse_term(binding: Mapping[str, Any]) -> Term:
    kind = binding.get("type")
    value = binding.get("value", "")
    if kind == "uri":
        return Term(value=str(value), type="uri")
    if kind == "bnode":
        return Term(value=str(value), type="bnode")
    if kind in ("literal", "typed-literal"):  # "typed-literal" is the pre-1.1 spelling
        return Term(
            value=str(value),
            type="literal",
            lang=binding.get("xml:lang"),
            datatype=binding.get("datatype"),
        )
    # Anything else (e.g. RDF-star "triple" from GraphDB) is surfaced as a plain literal.
    return Term(value=str(value), type="literal")


def parse_select_json(payload: Mapping[str, Any]) -> list[dict[str, Term]]:
    """Parse an ``application/sparql-results+json`` SELECT payload.

    Unbound variables are simply absent from a row.
    """
    try:
        bindings = payload["results"]["bindings"]
    except (KeyError, TypeError) as exc:
        raise ValueError("not a SPARQL SELECT results document") from exc
    return [{var: _parse_term(term) for var, term in row.items()} for row in bindings]


def parse_ask_json(payload: Mapping[str, Any]) -> bool:
    """Parse an ``application/sparql-results+json`` ASK payload."""
    value = payload.get("boolean") if isinstance(payload, Mapping) else None
    if not isinstance(value, bool):
        raise ValueError("not a SPARQL ASK results document")
    return value


def rows_to_strings(rows: Iterable[Mapping[str, Term]]) -> list[dict[str, str]]:
    """Flatten rows to ``{var: value}`` for API output."""
    return [{var: term.value for var, term in row.items()} for row in rows]
