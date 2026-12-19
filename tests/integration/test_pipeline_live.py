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
        # KG update (EXPLORER_AND_KG_UPDATE.md §B): exceptions on huruf, deadlines as data
        ("Apa pengecualian terhadap kewajiban dalam Pasal 43?", "/pasal/50/ayat/1"),
        (
            "Berapa batas waktu pemberitahuan jika terjadi kegagalan Pelindungan Data Pribadi?",
            "/pasal/46/ayat/1",
        ),
    ],
)
def test_live_query(client, question, expected_iri_part):
    response = client.post("/api/v1/query", json={"query": question})
    assert response.status_code == 200, response.text
    body = response.json()
    source = next(s for s in body["sources"] if s["name"] == "graphdb")
    assert source["error"] is None, source
    assert source["row_count"] > 0, source["sparql"]
    assert body["references"], body["answer"]
    uris = [ref["uri"] for ref in body["references"]] + [
        value for row in source["rows"] for value in row.values()
    ]
    assert any(expected_iri_part in uri for uri in uris), (source["sparql"], uris[:20])


def test_live_mixed_question_uses_both_sources(client):
    if not get_settings().wikidata.user_agent:
        pytest.skip("WIKIDATA__USER_AGENT is not set in .env")
    question = "Kapan UU PDP diundangkan dan siapa yang menandatanganinya?"
    response = client.post("/api/v1/query", json={"query": question, "include_rows": False})
    assert response.status_code == 200, response.text
    body = response.json()
    assert "wikidata" in {s["name"] for s in body["sources"]}, body["sources"]
    assert all(s["error"] is None for s in body["sources"]), body["sources"]
    assert any(ref["source"] == "wikidata" for ref in body["references"]), body["answer"]
    assert "Joko Widodo" in body["answer"]
    assert "**Referensi**" in body["answer"] and "Wikidata:" in body["answer"]


def test_live_out_of_scope(client):
    response = client.post("/api/v1/query", json={"query": "Bagaimana cara membuat nasi goreng?"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["intent"] == "out_of_scope"
    assert body["sources"] == [] and body["references"] == []
