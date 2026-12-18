"""FastAPI dependencies: read shared objects built in the lifespan from ``app.state``."""

from __future__ import annotations

from fastapi import Request

from app.sparql.client import AsyncSparqlClient


def get_graphdb_client(request: Request) -> AsyncSparqlClient:
    return request.app.state.graphdb_client


def get_ontology_query(request: Request) -> str:
    return request.app.state.ontology_query
