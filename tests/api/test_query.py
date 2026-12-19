from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.api.deps import get_pipeline
from app.core.errors import AllSourcesFailedError, LLMError
from app.main import create_app
from app.sources.graphdb.connection import (
    ASK_NONEMPTY,
    ASK_UU_PDP,
    COUNT_TRIPLES,
    load_ontology_query,
)
from tests.conftest import ENDPOINT, make_settings
from tests.fakes import ScriptedChatModel
from tests.sources.test_graphdb_connection import count_json
from tests.sources.test_graphdb_source import ROWS_JSON, SCHEMA_TTL, VALID

ONTOLOGY_QUERY = load_ontology_query()
QUESTION = "Apa saja kewajiban Prosesor Data Pribadi?"


def graphdb_handler(request: httpx.Request) -> httpx.Response:
    query = parse_qs(request.content.decode())["query"][0]
    if query in (ASK_NONEMPTY, ASK_UU_PDP):
        return httpx.Response(200, json={"head": {}, "boolean": True})
    if query == COUNT_TRIPLES:
        return httpx.Response(200, json=count_json(6196))
    if query == ONTOLOGY_QUERY:
        return httpx.Response(200, text=SCHEMA_TTL, headers={"content-type": "text/turtle"})
    return httpx.Response(200, json=ROWS_JSON)  # the generated SELECT


@pytest.fixture
def gdb():
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ENDPOINT).mock(side_effect=graphdb_handler)
        yield mock


def app_with_llms(sparql: list, synthesizer: list):
    llms = {
        "sparql": ScriptedChatModel(responses=sparql),
        "synthesizer": ScriptedChatModel(responses=synthesizer),
    }
    return create_app(make_settings(), llm_factory=lambda role: llms[role]), llms


def test_query_end_to_end(gdb):
    app, llms = app_with_llms(
        [VALID], ["Prosesor Data Pribadi wajib memproses sesuai perintah Pengendali [G1]."]
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": QUESTION})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"].endswith("[G1].")
    assert body["intent"] == "norm_lookup"
    assert body["language"] == "id"
    assert body["model"] == make_settings().gemini.model
    assert body["references"] == [
        {
            "ref_id": "G1",
            "source": "graphdb",
            "uri": "https://example.org/uu/data/2022/27/pasal/51/ayat/1",
            "label": "Kewajiban — Pasal 51 ayat (1)",
        }
    ]
    [source] = body["sources"]
    assert source["name"] == "graphdb"
    assert source["row_count"] == 1 and len(source["rows"]) == 1
    assert source["error"] is None
    assert source["sparql"].rstrip().endswith("LIMIT 100")
    assert response.headers["x-request-id"]
    assert QUESTION in llms["sparql"].prompt_text()


def test_include_rows_false(gdb):
    app, _ = app_with_llms([VALID], ["Jawaban [G1]."])
    with TestClient(app) as client:
        body = client.post("/api/v1/query", json={"query": QUESTION, "include_rows": False}).json()
    assert body["sources"][0]["rows"] == []
    assert body["sources"][0]["row_count"] == 1


@pytest.mark.parametrize("query", ["", "ab", "   ab   ", "x" * 1001])
def test_query_length_validation(gdb, query):
    app, _ = app_with_llms([], [])
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": query})
    assert response.status_code == 422


def test_missing_api_key_gives_503(gdb):
    app = create_app(make_settings())  # real factory, no GEMINI__API_KEY
    with TestClient(app) as client:
        assert app.state.startup_errors == ["gemini: GEMINI__API_KEY is not set"]
        response = client.post("/api/v1/query", json={"query": QUESTION})
        health = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "PipelineUnavailableError"
    assert "GEMINI__API_KEY" in body["detail"]
    assert body["request_id"] == response.headers["x-request-id"]
    assert health.status_code == 200  # the rest of the app still works


class RaisingPipeline:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def run(self, question: str):
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (AllSourcesFailedError({"graphdb": "GraphDB down"}), 502),
        (LLMError("answer synthesis: quota exceeded"), 502),
    ],
)
def test_error_mapping(gdb, exc, status):
    app, _ = app_with_llms([], [])
    app.dependency_overrides[get_pipeline] = lambda: RaisingPipeline(exc)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query", json={"query": QUESTION}, headers={"X-Request-ID": "abc-123"}
        )
    assert response.status_code == status
    assert response.json() == {
        "error": type(exc).__name__,
        "detail": str(exc),
        "request_id": "abc-123",
    }
