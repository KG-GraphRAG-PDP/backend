"""Entity explorer: GET /api/v1/entities and GET /api/v1/entities/detail.

Read-only, fixed parameterised SPARQL against GraphDB (EXPLORER_AND_KG_UPDATE.md §A).
No pipeline, no LLM, no Wikidata.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_explorer
from app.api.schemas import EntityDetailOut, EntityPageOut
from app.core.errors import EntityNotFoundError
from app.sources.graphdb.explorer import GraphDBExplorer

router = APIRouter(prefix="/api/v1/entities", tags=["explorer"])

_IDENTIFIER_HELP = (
    "Absolute http(s) IRI or a prefixed name with a known prefix "
    "(uu, doc, rdf, rdfs, owl, skos, eli, xsd), e.g. uu:Pasal."
)


@router.get("", response_model=EntityPageOut)
async def list_entities(
    explorer: Annotated[GraphDBExplorer, Depends(get_explorer)],
    q: Annotated[
        str | None,
        Query(max_length=100, description="Case-insensitive substring of the label"),
    ] = None,
    type_: Annotated[
        str | None,
        Query(
            alias="type",
            max_length=500,
            description=f"Only entities of this class. {_IDENTIFIER_HELP}",
        ),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> EntityPageOut:
    """Entities of the UU PDP graph (IRIs under https://example.org/uu/ that have a type),
    labelled ones first, sorted by label. Only stated types are shown (no inference)."""
    page = await explorer.list_entities(q, type_, limit, offset)
    return EntityPageOut.model_validate(page.model_dump())


@router.get("/detail", response_model=EntityDetailOut)
async def entity_detail(
    explorer: Annotated[GraphDBExplorer, Depends(get_explorer)],
    uri: Annotated[
        str,
        Query(
            max_length=500,
            description=f"The entity. {_IDENTIFIER_HELP} URL-encode it (encodeURIComponent).",
        ),
    ],
    inferred: Annotated[
        bool, Query(description="Also return triples derived by GraphDB reasoning")
    ] = False,
) -> EntityDetailOut:
    """One entity's properties with their values, and the entities that reference it."""
    detail = await explorer.get_entity(uri, inferred=inferred)
    if detail is None:
        raise EntityNotFoundError(f"no triples about {uri} in the knowledge graph")
    return EntityDetailOut.model_validate(detail.model_dump())
