"""End-to-end /api/v1/query against the real GraphDB and the real Gemini API.

Run with:  GRAPHDB_INTEGRATION=1 pytest -m integration   (needs GEMINI__API_KEY in .env)
Costs a few Gemini calls per question.
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("GRAPHDB_INTEGRATION") != "1",
        reason="set GRAPHDB_INTEGRATION=1 to run against the real GraphDB",
    ),
]


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    key = settings.gemini.api_key
    if key is None or not key.get_secret_value():
        pytest.skip("GEMINI__API_KEY is not set in .env")
    from app.main import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.mark.parametrize(
    ("question", "expected_iri_part"),
    [
        ("Apa saja kewajiban Prosesor Data Pribadi?", "/pasal/51"),
        ("Apa yang dimaksud dengan Data Pribadi?", "/pasal/1/angka/1"),
        ("What are the specific categories of personal data?", "/pasal/4/ayat/2"),
    ],
)
def test_live_query(client, question, expected_iri_part):
    response = client.post("/api/v1/query", json={"query": question})
    assert response.status_code == 200, response.text
    body = response.json()
    source = body["sources"][0]
    assert source["error"] is None, source
    assert source["row_count"] > 0, source["sparql"]
    assert body["references"], body["answer"]
    uris = [ref["uri"] for ref in body["references"]] + [
        value for row in source["rows"] for value in row.values()
    ]
    assert any(expected_iri_part in uri for uri in uris), (source["sparql"], uris[:20])
