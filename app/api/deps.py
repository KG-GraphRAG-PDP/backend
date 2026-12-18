"""FastAPI dependencies: read shared objects built in the lifespan from ``app.state``."""

from __future__ import annotations

from fastapi import Request

from app.core.config import Settings
from app.core.errors import PipelineUnavailableError
from app.pipeline.orchestrator import GraphRAGPipeline
from app.sparql.client import AsyncSparqlClient


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings


def get_graphdb_client(request: Request) -> AsyncSparqlClient:
    return request.app.state.graphdb_client


def get_ontology_query(request: Request) -> str:
    return request.app.state.ontology_query


def get_pipeline(request: Request) -> GraphRAGPipeline:
    pipeline = getattr(request.app.state, "pipeline", None)
    if pipeline is None:
        errors = getattr(request.app.state, "startup_errors", []) or ["not initialised"]
        raise PipelineUnavailableError("query pipeline unavailable: " + "; ".join(errors))
    return pipeline
