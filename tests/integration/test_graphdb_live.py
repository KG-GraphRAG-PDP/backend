"""Live check against the GraphDB instance configured in .env.

Run with:  GRAPHDB_INTEGRATION=1 pytest -m integration
"""

from __future__ import annotations

import os

import httpx
import pytest

from app.core.config import get_settings
from app.sparql.graphdb import build_graphdb_client, check_graphdb, load_ontology_query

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
