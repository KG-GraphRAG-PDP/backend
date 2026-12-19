from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from app.api.deps import get_graphdb_client, get_ontology_query
from app.sources.graphdb.connection import check_graphdb, check_reachable
from app.sparql.client import AsyncSparqlClient

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    graphdb: Literal["ok", "down"]


@router.get("/health", response_model=HealthResponse)
async def health(
    client: Annotated[AsyncSparqlClient, Depends(get_graphdb_client)],
) -> HealthResponse:
    """Liveness: one ``ASK { ?s ?p ?o }`` against GraphDB."""
    reachable = await check_reachable(client)
    return HealthResponse(
        status="ok" if reachable.ok else "degraded",
        graphdb="ok" if reachable.ok else "down",
    )


@router.get("/health/graphdb")
async def health_graphdb(
    request: Request,
    client: Annotated[AsyncSparqlClient, Depends(get_graphdb_client)],
    ontology_query: Annotated[str, Depends(get_ontology_query)],
) -> dict[str, Any]:
    """Full GraphDB self-check (connectivity, size, UU PDP data, ontology schema)."""
    status = await check_graphdb(client, ontology_query)
    request.app.state.graphdb_status = status
    return status.to_dict()
