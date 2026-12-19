"""Local SPARQL safety checks (rdflib parser), applied before a query reaches an endpoint."""

from __future__ import annotations

import re
from typing import Literal

from pyparsing import ParseException
from rdflib.plugins.sparql import prepareQuery
from rdflib.plugins.sparql.parser import parseUpdate
from rdflib.plugins.sparql.parserutils import CompValue

from app.core.errors import InvalidSparqlError

QueryForm = Literal["SELECT", "ASK", "CONSTRUCT", "DESCRIBE"]

DEFAULT_MAX_CHARS = 20_000

_ALGEBRA_FORMS: dict[str, QueryForm] = {
    "SelectQuery": "SELECT",
    "AskQuery": "ASK",
    "ConstructQuery": "CONSTRUCT",
    "DescribeQuery": "DESCRIBE",
}

_FENCE_RE = re.compile(r"```(?:sparql|rq)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_code_fences(text: str) -> str:
    """Return the body of the first Markdown code block, or the stripped text if there is none."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip().strip("`").strip()


def _parse(query: str, *, max_chars: int):
    if not query or not query.strip():
        raise InvalidSparqlError("query is empty")
    if len(query) > max_chars:
        raise InvalidSparqlError(f"query is too long ({len(query)} > {max_chars} characters)")
    try:
        parsed = prepareQuery(query)
    except Exception as query_exc:  # noqa: BLE001 - rdflib raises several exception types
        try:
            parseUpdate(query)
        except Exception:  # noqa: BLE001 - not an Update either: report the query parse error
            raise InvalidSparqlError(f"SPARQL syntax error: {_describe(query_exc)}") from query_exc
        raise InvalidSparqlError("SPARQL Update is not allowed (read-only endpoint)") from None
    if _uses_service(parsed.algebra):
        # SERVICE makes the triplestore itself fetch an arbitrary URL (SSRF risk).
        raise InvalidSparqlError("SERVICE (federated query) is not allowed")
    return parsed


def _uses_service(algebra: CompValue) -> bool:
    """True if a SERVICE clause appears anywhere, incl. OPTIONAL, UNION or FILTER EXISTS."""
    stack: list[object] = [algebra]
    while stack:
        node = stack.pop()
        if isinstance(node, CompValue):
            if node.name == "ServiceGraphPattern":
                return True
            stack.extend(node.values())
        elif isinstance(node, list | tuple):
            stack.extend(node)
    return False


def _describe(exc: Exception) -> str:
    if isinstance(exc, ParseException):
        return f"{exc.msg} at line {exc.lineno}, column {exc.col}"
    return str(exc) or type(exc).__name__


def inspect_query(query: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> QueryForm:
    """Validate a read query and return its form.

    Raises ``InvalidSparqlError`` when the query is empty, too long, unparsable, an Update,
    or uses SERVICE.
    """
    parsed = _parse(query, max_chars=max_chars)
    form = _ALGEBRA_FORMS.get(parsed.algebra.name)
    if form is None:
        raise InvalidSparqlError(f"unsupported query form: {parsed.algebra.name}")
    return form


def ensure_select_with_limit(query: str, *, limit: int, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Require a SELECT query; append ``LIMIT limit`` when it has none. Re-validates the result."""
    parsed = _parse(query, max_chars=max_chars)
    form = _ALGEBRA_FORMS.get(parsed.algebra.name)
    if form != "SELECT":
        raise InvalidSparqlError(f"only SELECT queries are allowed here, got {form or 'unknown'}")
    top = parsed.algebra.p
    # LIMIT/OFFSET compile to a Slice; OFFSET alone is a Slice with no "length" key.
    # (Use `in`: rdflib's CompValue.get() returns the key name for missing keys.)
    if top.name == "Slice" and "length" in top:
        return query
    limited = f"{query.rstrip()}\nLIMIT {limit}"
    _parse(limited, max_chars=max_chars + 32)
    return limited
