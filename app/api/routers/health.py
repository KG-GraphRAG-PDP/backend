from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from app.api.deps import get_graphdb_client, get_ontology_query, get_wikidata_source
from app.sources.graphdb.connection import check_graphdb, check_reachable
from app.sources.wikidata import WikidataSource
from app.sparql.client import AsyncSparqlClient

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    graphdb: Literal["ok", "down"]
    # stale: the last refresh failed and the last good card is being served.
    # disabled: WIKIDATA__USER_AGENT is not set.
    wikidata: Literal["ok", "stale", "down", "disabled"]


@router.get("/health", response_model=HealthResponse)
async def health(
    client: Annotated[AsyncSparqlClient, Depends(get_graphdb_client)],
    wikidata: Annotated[WikidataSource | None, Depends(get_wikidata_source)],
) -> HealthResponse:
    """Liveness: one ``ASK { ?s ?p ?o }`` against GraphDB, and the Wikidata card's state
    (Wikidata itself is only queried when the cached card has expired)."""
    reachable = await check_reachable(client)
    wikidata_status = await wikidata.status() if wikidata is not None else "disabled"
    ok = reachable.ok and wikidata_status == "ok"
    return HealthResponse(
        status="ok" if ok else "degraded",
        graphdb="ok" if reachable.ok else "down",
        wikidata=wikidata_status,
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
