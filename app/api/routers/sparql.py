"""POST /api/v1/sparql: raw SPARQL to GraphDB, response passed through unchanged (§1.2).

Depends only on the SPARQL layer (guard + GraphDB client): no pipeline, no LLM, no Wikidata.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response

from app.api.deps import get_graphdb_client, get_settings_dep, require_api_key
from app.core.config import Settings
from app.core.errors import InvalidSparqlError, UnsupportedMediaTypeError
from app.sparql.client import AsyncSparqlClient
from app.sparql.guard import QueryForm, ensure_select_with_limit, inspect_query

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["sparql"])

SPARQL_QUERY = "application/sparql-query"
JSON = "application/json"

ACCEPT_BY_FORM: dict[QueryForm, str] = {
    "SELECT": "application/sparql-results+json",
    "ASK": "application/sparql-results+json",
    "CONSTRUCT": "application/ld+json",
    "DESCRIBE": "application/ld+json",
}

_EXAMPLE = (
    "PREFIX uu: <https://example.org/uu/ontology#>\n"
    "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
    "SELECT ?norma ?label WHERE { ?norma a uu:Kewajiban ; rdfs:label ?label } LIMIT 10"
)

OPENAPI_EXTRA = {
    "requestBody": {
        "required": True,
        "content": {
            SPARQL_QUERY: {"schema": {"type": "string"}, "example": _EXAMPLE},
            JSON: {
                "schema": {
                    "type": "object",
                    "required": ["query"],
                    "properties": {"query": {"type": "string"}},
                },
                "example": {"query": _EXAMPLE},
            },
        },
    }
}

PASSTHROUGH_DESCRIPTION = (
    "GraphDB's response body, unchanged: SPARQL results JSON for SELECT/ASK, "
    "JSON-LD for CONSTRUCT/DESCRIBE."
)


async def _read_query(request: Request, max_chars: int) -> str:
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type not in (SPARQL_QUERY, JSON):
        raise UnsupportedMediaTypeError(
            f"Content-Type must be {SPARQL_QUERY} or {JSON}, got {media_type or 'none'!r}"
        )
    body = await request.body()
    if len(body) > max_chars * 4:  # cheap guard before decoding; exact check is in the guard
        raise InvalidSparqlError(f"query is too long (more than {max_chars} characters)")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSparqlError("request body is not valid UTF-8") from exc
    if media_type == SPARQL_QUERY:
        return text
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidSparqlError(f"request body is not valid JSON: {exc.msg}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("query"), str):
        raise InvalidSparqlError('JSON body must be an object with a string "query" field')
    return payload["query"]


@router.post(
    "/sparql",
    dependencies=[Depends(require_api_key)],
    openapi_extra=OPENAPI_EXTRA,
    response_class=Response,
    responses={
        200: {
            "description": PASSTHROUGH_DESCRIPTION,
            "content": {"application/sparql-results+json": {}, "application/ld+json": {}},
        },
        400: {"description": "Invalid SPARQL, SPARQL Update, or rejected by GraphDB"},
        401: {"description": "Missing or invalid X-API-Key (only when API__API_KEY is set)"},
        415: {"description": "Unsupported Content-Type"},
        502: {"description": "GraphDB unreachable or failed"},
        504: {"description": "GraphDB timed out"},
    },
)
async def sparql(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    client: Annotated[AsyncSparqlClient, Depends(get_graphdb_client)],
) -> Response:
    """Run a read-only SPARQL query on GraphDB and return GraphDB's response unchanged.

    Send the query as the raw body with `Content-Type: application/sparql-query`, or as
    `{"query": "..."}` with `Content-Type: application/json`. SPARQL Update is rejected.
    A SELECT without LIMIT gets `LIMIT SPARQL__DEFAULT_LIMIT` appended.
    """
    cfg = settings.sparql
    query = await _read_query(request, cfg.max_query_chars)
    form = inspect_query(query, max_chars=cfg.max_query_chars)
    if form == "SELECT":
        query = ensure_select_with_limit(
            query, limit=cfg.default_limit, max_chars=cfg.max_query_chars
        )

    started = time.perf_counter()
    upstream = await client.raw(query, ACCEPT_BY_FORM[form])
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    client.raise_for_status(upstream)  # 4xx -> 400 with GraphDB's message, 5xx -> 502

    logger.info(
        "direct SPARQL %s: %d bytes from GraphDB in %d ms",
        form,
        len(upstream.content),
        elapsed_ms,
    )
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers={
            "Content-Type": upstream.headers.get("content-type", ACCEPT_BY_FORM[form]),
            "X-Query-Form": form,
            "X-Elapsed-Ms": str(elapsed_ms),
        },
    )
