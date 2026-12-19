"""FastAPI dependencies: read shared objects built in the lifespan from ``app.state``."""

from __future__ import annotations

import secrets

from fastapi import Request

from app.core.config import Settings
from app.core.errors import PipelineUnavailableError, UnauthorizedError
from app.pipeline.orchestrator import GraphRAGPipeline
from app.sources.graphdb.explorer import GraphDBExplorer
from app.sources.wikidata import WikidataSource
from app.sparql.client import AsyncSparqlClient


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_graphdb_client(request: Request) -> AsyncSparqlClient:
    return request.app.state.graphdb_client


def get_ontology_query(request: Request) -> str:
    return request.app.state.ontology_query


def get_explorer(request: Request) -> GraphDBExplorer:
    return request.app.state.explorer


def get_wikidata_source(request: Request) -> WikidataSource | None:
    """None when the source is disabled (no WIKIDATA__USER_AGENT)."""
    return getattr(request.app.state, "wikidata_source", None)


def get_pipeline(request: Request) -> GraphRAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        errors = getattr(request.app.state, "startup_errors", []) or ["not initialised"]
        raise PipelineUnavailableError("query pipeline unavailable: " + "; ".join(errors))
    return pipeline


def require_api_key(request: Request) -> None:
    """Enforce ``X-API-Key`` when ``API__API_KEY`` is set; a no-op otherwise."""
    expected = request.app.state.settings.api.api_key
    if expected is None:
        return
    supplied = request.headers.get("x-api-key", "")
    if not secrets.compare_digest(
        supplied.encode("utf-8"), expected.get_secret_value().encode("utf-8")
    ):
        raise UnauthorizedError("missing or invalid X-API-Key header")
