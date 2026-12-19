"""Fixed SPARQL for the entity explorer, and the input checks that make filling it safe.

User input never reaches SPARQL as raw text (EXPLORER_AND_KG_UPDATE.md §A5):

- a search string becomes an escaped literal (``rdflib.Literal(...).n3()``) after control
  characters are stripped and its length is capped;
- an entity or class identifier must be an absolute http(s) IRI or a prefixed name with a
  known prefix, and is written as ``<iri>``;
- limit and offset must be integers in range.

Every filled query is then checked by the SPARQL guard (SELECT only) before it is sent.
"""

from __future__ import annotations

import re
from pathlib import Path

from rdflib import Literal

from app.core.errors import InvalidEntityIdentifierError, InvalidSparqlError
from app.sparql.guard import inspect_query

QUERIES_DIR = Path(__file__).resolve().parent / "queries"

PREFIXES: dict[str, str] = {
    "uu": "https://example.org/uu/ontology#",
    "doc": "https://example.org/uu/data/2022/27/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "eli": "http://data.europa.eu/eli/ontology#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
}

MAX_SEARCH_CHARS = 100
MAX_IDENTIFIER_CHARS = 500
MAX_LIMIT = 200
INCOMING_CAP = 500  # entity_incoming.rq asks for one row more to detect truncation
_MAX_QUERY_CHARS = 20_000

# fullmatch() is used everywhere: "$" would also accept a trailing newline.
_IRI_RE = re.compile(r'https?://[^\s<>"{}|\\^`]+')
_PREFIXED_RE = re.compile(r"([A-Za-z][A-Za-z0-9_-]*):([A-Za-z0-9_\-./#]*)")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


def clean_search(q: str | None) -> str | None:
    """Strip control characters and surrounding blanks, cap the length; None if empty."""
    if q is None:
        return None
    cleaned = _CONTROL_RE.sub("", q).strip()[:MAX_SEARCH_CHARS]
    return cleaned or None


def resolve_identifier(value: str) -> str:
    """Absolute http(s) IRI or known prefixed name (e.g. ``uu:Pasal``) -> absolute IRI.

    Raises ``InvalidEntityIdentifierError`` for anything else.
    """
    text = value.strip()
    if len(text) > MAX_IDENTIFIER_CHARS:
        raise InvalidEntityIdentifierError(
            f"identifier is longer than {MAX_IDENTIFIER_CHARS} characters"
        )
    if _IRI_RE.fullmatch(text):
        return text
    match = _PREFIXED_RE.fullmatch(text)
    if match and match.group(1) in PREFIXES:
        iri = PREFIXES[match.group(1)] + match.group(2)
        if _IRI_RE.fullmatch(iri):
            return iri
    known = ", ".join(f"{p}:" for p in PREFIXES)
    raise InvalidEntityIdentifierError(
        f"not an absolute http(s) IRI or a prefixed name with a known prefix ({known}): "
        f"{text[:100]!r}"
    )


def compact_iri(iri: str) -> str | None:
    """``http://www.w3.org/2000/01/rdf-schema#label`` -> ``rdfs:label``; None if no prefix fits.

    Used as a fallback label for unlabelled properties and values.
    """
    best: tuple[str, str] | None = None
    for prefix, namespace in PREFIXES.items():
        if iri.startswith(namespace) and len(iri) > len(namespace):
            if best is None or len(namespace) > len(PREFIXES[best[0]]):
                best = (prefix, iri[len(namespace) :])
    return f"{best[0]}:{best[1]}" if best else None


def _iri_term(iri: str) -> str:
    """``<iri>`` for an already resolved IRI (re-checked: this is the injection boundary)."""
    if not _IRI_RE.fullmatch(iri):
        raise InvalidEntityIdentifierError(f"not an absolute http(s) IRI: {iri[:100]!r}")
    return f"<{iri}>"


def _int_in_range(name: str, value: int, low: int, high: int | None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < low or (high is not None and value > high):
        raise ValueError(f"{name} out of range: {value}")
    return value


class ExplorerQueries:
    """Loads the ``.rq`` templates and fills them with validated values only."""

    def __init__(self, directory: Path = QUERIES_DIR) -> None:
        self._templates = {
            name: (directory / f"{name}.rq").read_text(encoding="utf-8")
            for name in ("entities_list", "entities_count", "entity_outgoing", "entity_incoming")
        }

    def list(self, q: str | None, type_iri: str | None, limit: int, offset: int) -> str:
        return self._fill(
            "entities_list",
            {
                **self._filters(q, type_iri),
                "#LIMIT#": str(_int_in_range("limit", limit, 1, MAX_LIMIT)),
                "#OFFSET#": str(_int_in_range("offset", offset, 0, None)),
            },
        )

    def count(self, q: str | None, type_iri: str | None) -> str:
        return self._fill("entities_count", self._filters(q, type_iri))

    def outgoing(self, iri: str) -> str:
        return self._fill("entity_outgoing", {"#URI#": _iri_term(iri)})

    def incoming(self, iri: str) -> str:
        return self._fill("entity_incoming", {"#URI#": _iri_term(iri)})

    @staticmethod
    def _filters(q: str | None, type_iri: str | None) -> dict[str, str]:
        search = clean_search(q)
        return {
            "#TYPE_FILTER#": f"?entity a {_iri_term(type_iri)} ." if type_iri else "",
            "#LABEL_FILTER#": (
                f"FILTER(CONTAINS(LCASE(STR(?l)), LCASE({Literal(search).n3()})))" if search else ""
            ),
        }

    def _fill(self, name: str, values: dict[str, str]) -> str:
        query = self._templates[name]
        for placeholder, value in values.items():
            query = query.replace(placeholder, value)
        if inspect_query(query, max_chars=_MAX_QUERY_CHARS) != "SELECT":
            raise InvalidSparqlError(f"{name}: filled template is not a SELECT query")
        return query
