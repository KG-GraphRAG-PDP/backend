"""Live check against the GraphDB instance configured in .env.

Run with:  GRAPHDB_INTEGRATION=1 pytest -m integration
"""

from __future__ import annotations

import os

import httpx
import pytest

from app.core.config import get_settings
from app.sources.graphdb.connection import build_graphdb_client, check_graphdb, load_ontology_query
from app.sources.graphdb.prompts import FEW_SHOT_EXAMPLES, add_missing_prefixes
from app.sparql.guard import ensure_select_with_limit

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("GRAPHDB_INTEGRATION") != "1",
        reason="set GRAPHDB_INTEGRATION=1 to run against the real GraphDB",
    ),
]


async def test_live_graphdb_passes_all_checks():
    settings = get_settings()
    async with httpx.AsyncClient() as http:
        client = build_graphdb_client(settings, http)
        status = await check_graphdb(client, load_ontology_query())

    failures = {c.name: c.error for c in status.checks if not c.ok}
    assert status.ok, f"GraphDB checks failed at {status.endpoint}: {failures}"
    schema = next(c for c in status.checks if c.name == "ontology_schema")
    assert schema.value > 0


@pytest.mark.parametrize(
    ("question", "query"), FEW_SHOT_EXAMPLES, ids=[q for q, _ in FEW_SHOT_EXAMPLES]
)
async def test_few_shot_example_returns_rows(question, query):
    """Every few-shot query must be valid on the real data and return results."""
    settings = get_settings()
    guarded = ensure_select_with_limit(add_missing_prefixes(query), limit=100)
    async with httpx.AsyncClient() as http:
        rows = await build_graphdb_client(settings, http).select(guarded)
    assert rows, f"few-shot example returned no rows: {question}"


# -- entity explorer (EXPLORER_AND_KG_UPDATE.md §A8) ---------------------------------------------

P46 = "https://example.org/uu/data/2022/27/pasal/46/ayat/1"


@pytest.fixture
async def explorer():
    from app.sources.graphdb.explorer import GraphDBExplorer

    async with httpx.AsyncClient() as http:
        yield GraphDBExplorer(build_graphdb_client(get_settings(), http))


async def test_live_entity_list_total(explorer):
    page = await explorer.list_entities(None, None, 50, 0)
    assert page.total == 676
    assert len(page.items) == 50
    assert all(item.label for item in page.items)  # labelled entities come first


async def test_live_entity_search(explorer):
    page = await explorer.list_entities("pengendali", None, 50, 0)
    assert page.total == 2
    assert {item.uri for item in page.items} == {
        "https://example.org/uu/data/2022/27/konsep/pengendali-data-pribadi",
        "https://example.org/uu/ontology#PengendaliDataPribadi",
    }


async def test_live_entity_type_filter(explorer):
    page = await explorer.list_entities(None, "uu:Pasal", 200, 0)
    assert page.total == 76
    assert all("https://example.org/uu/ontology#Pasal" in item.types for item in page.items)


async def test_live_entity_detail(explorer):
    detail = await explorer.get_entity(P46)
    props = {p.property: p for p in detail.properties}
    assert "https://example.org/uu/ontology#teks" in props
    assert len(props["https://example.org/uu/ontology#has_part"].values) == 2
    refs = next(
        g for g in detail.referenced_by if g.property == "https://example.org/uu/ontology#refers_to"
    )
    assert {s.uri for s in refs.subjects} == {
        "https://example.org/uu/data/2022/27/pasal/46/ayat/2",
        "https://example.org/uu/data/2022/27/pasal/57/ayat/1",
    }
    assert detail.label == "ayat (1)"
    assert await explorer.get_entity("https://example.org/uu/data/2022/27/pasal/999") is None
