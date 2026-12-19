from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.core.config import ApiSettings, GraphDBSettings, Settings, SparqlSettings
from app.main import create_app
from tests.api.test_query import graphdb_handler
from tests.conftest import ENDPOINT

URL = "/api/v1/sparql"
SELECT = "SELECT ?s WHERE { ?s ?p ?o }"
SELECT_BYTES = (
    b'{"head":{"vars":["s"]},"results":{"bindings":[{"s":{"type":"uri","value":"urn:x"}}]}}'
)
SELECT_TYPE = "application/sparql-results+json;charset=UTF-8"
JSONLD_BYTES = (
    b'[ {\n  "@id" : "urn:x",\n  "urn:p" : [ { "@value" : "v", "@language" : "id" } ]\n} ]'
)


def settings(*, api: ApiSettings | None = None, sparql: SparqlSettings | None = None) -> Settings:
    return Settings(
        _env_file=None,
        graphdb=GraphDBSettings(query_endpoint=ENDPOINT),
        sparql=sparql or SparqlSettings(),
        api=api or ApiSettings(),
    )


class FakeGraphDB:
    """Answers the startup checks, then records and answers direct SPARQL requests."""

    def __init__(self, response: httpx.Response | Exception | None = None) -> None:
        self.response = response
        self.requests: list[httpx.Request] = []
        self.started = False  # set once the app's startup checks have run

    def __call__(self, request: httpx.Request) -> httpx.Response:
        query = parse_qs(request.content.decode())["query"][0]
        if not self.started:
            return graphdb_handler(request)  # startup self-check queries
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        if self.response is not None:
            return self.response
        if request.headers["accept"] == "application/ld+json":
            return httpx.Response(
                200, content=JSONLD_BYTES, headers={"content-type": "application/ld+json"}
            )
        if query.lstrip().upper().startswith("ASK"):
            return httpx.Response(
                200, content=b'{"head":{},"boolean":true}', headers={"content-type": SELECT_TYPE}
            )
        return httpx.Response(200, content=SELECT_BYTES, headers={"content-type": SELECT_TYPE})

    @property
    def sent(self) -> dict[str, str]:
        return {k: v[0] for k, v in parse_qs(self.requests[-1].content.decode()).items()}


@pytest.fixture
def graphdb():
    fake = FakeGraphDB()
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ENDPOINT).mock(side_effect=fake)
        yield fake


@pytest.fixture
def client(graphdb):
    with TestClient(create_app(settings())) as test_client:
        graphdb.started = True
        yield test_client


def post_raw(client, query: str, content_type: str = "application/sparql-query", **headers):
    return client.post(
        URL, content=query.encode(), headers={"Content-Type": content_type, **headers}
    )


def test_select_raw_body_is_passed_through(client, graphdb):
    response = post_raw(client, SELECT)
    assert response.status_code == 200
    assert response.content == SELECT_BYTES  # byte-for-byte passthrough
    assert response.headers["content-type"] == SELECT_TYPE
    assert response.headers["x-query-form"] == "SELECT"
    assert int(response.headers["x-elapsed-ms"]) >= 0
    request = graphdb.requests[-1]
    assert request.headers["accept"] == "application/sparql-results+json"
    assert graphdb.sent["query"] == f"{SELECT}\nLIMIT 1000"  # default limit appended
    assert graphdb.sent["infer"] == "true"


def test_existing_limit_is_kept(client, graphdb):
    post_raw(client, SELECT + " LIMIT 5")
    assert graphdb.sent["query"] == SELECT + " LIMIT 5"


def test_json_body_and_charset_parameter(client, graphdb):
    response = client.post(
        URL,
        json={"query": "ASK { ?s ?p ?o }"},
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    assert response.status_code == 200
    assert response.json() == {"head": {}, "boolean": True}
    assert response.headers["x-query-form"] == "ASK"
    assert graphdb.sent["query"] == "ASK { ?s ?p ?o }"  # no LIMIT for ASK
    assert graphdb.requests[-1].headers["accept"] == "application/sparql-results+json"


@pytest.mark.parametrize(
    ("query", "form"),
    [
        ("CONSTRUCT WHERE { ?s ?p ?o }", "CONSTRUCT"),
        ("DESCRIBE <https://example.org/uu/data/2022/27/pasal/46>", "DESCRIBE"),
    ],
)
def test_graph_queries_return_jsonld(client, graphdb, query, form):
    response = post_raw(client, query, "application/sparql-query; charset=UTF-8")
    assert response.status_code == 200
    assert response.content == JSONLD_BYTES
    assert response.headers["content-type"] == "application/ld+json"
    assert response.headers["x-query-form"] == form
    assert graphdb.requests[-1].headers["accept"] == "application/ld+json"
    assert graphdb.sent["query"] == query  # no LIMIT added to graph queries


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", ""])
def test_unsupported_content_type(client, graphdb, content_type):
    response = post_raw(client, SELECT, content_type)
    assert response.status_code == 415
    assert response.json()["error"] == "UnsupportedMediaTypeError"
    assert graphdb.requests == []


@pytest.mark.parametrize(
    ("query", "detail"),
    [
        ("DELETE WHERE { ?s ?p ?o }", "Update is not allowed"),
        ("INSERT DATA { <urn:a> <urn:b> <urn:c> }", "Update is not allowed"),
        ("DROP ALL", "Update is not allowed"),
        ("SELECT * WHERE { ?s ?p ", "syntax error"),
        ("", "empty"),
        ("SELECT * WHERE { SERVICE <http://169.254.169.254/> { ?s ?p ?o } }", "SERVICE"),
    ],
)
def test_guard_rejections_never_reach_graphdb(client, graphdb, query, detail):
    response = post_raw(client, query)
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "InvalidSparqlError"
    assert detail in body["detail"]
    assert body["request_id"] == response.headers["x-request-id"]
    assert graphdb.requests == []


@pytest.mark.parametrize(
    "body", [b"{not json", b'{"q": "ASK {}"}', b'["ASK { ?s ?p ?o }"]', b'{"query": 42}']
)
def test_bad_json_bodies(client, graphdb, body):
    response = client.post(URL, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert graphdb.requests == []


def test_too_long_query(graphdb):
    app = create_app(settings(sparql=SparqlSettings(max_query_chars=40)))
    with TestClient(app) as client:
        graphdb.started = True
        response = post_raw(client, SELECT + " " * 30 + "# padding")
    assert response.status_code == 400
    assert "too long" in response.json()["detail"]


def test_graphdb_400_maps_to_400_with_graphdb_message(client, graphdb):
    graphdb.response = httpx.Response(400, text="MALFORMED QUERY: Unknown function uu:foo")
    response = post_raw(client, SELECT)
    assert response.status_code == 400
    assert response.json()["error"] == "SparqlQueryRejectedError"
    assert response.json()["detail"] == "MALFORMED QUERY: Unknown function uu:foo"


@pytest.mark.parametrize(
    ("upstream", "status", "error"),
    [
        (httpx.Response(503, text="Service Unavailable"), 502, "SparqlEndpointError"),
        (httpx.ConnectError("connection refused"), 502, "SparqlEndpointError"),
        (httpx.ReadTimeout("timed out"), 504, "SparqlTimeoutError"),
    ],
)
def test_graphdb_failures(client, graphdb, upstream, status, error):
    graphdb.response = upstream
    response = post_raw(client, SELECT)
    assert response.status_code == status
    assert response.json()["error"] == error


def test_api_key_required_when_configured(graphdb):
    app = create_app(settings(api=ApiSettings(api_key="s3cret-key")))
    with TestClient(app) as client:
        graphdb.started = True
        missing = post_raw(client, SELECT)
        wrong = post_raw(client, SELECT, **{"X-API-Key": "nope"})
        right = post_raw(client, SELECT, **{"X-API-Key": "s3cret-key"})
        health = client.get("/health")
    assert missing.status_code == wrong.status_code == 401
    assert missing.json()["error"] == "UnauthorizedError"
    assert "s3cret-key" not in missing.text
    assert right.status_code == 200
    assert len(graphdb.requests) == 2  # the right one + /health's ASK; rejected ones never sent
    assert health.status_code == 200  # the key only protects /api/v1/sparql


def test_disabled_endpoint_is_404(graphdb):
    app = create_app(settings(api=ApiSettings(direct_sparql_enabled=False)))
    with TestClient(app) as client:
        response = post_raw(client, SELECT)
        openapi = client.get("/openapi.json").json()
    assert response.status_code == 404
    assert URL not in openapi["paths"]


def test_openapi_documents_both_body_types(client):
    operation = client.get("/openapi.json").json()["paths"][URL]["post"]
    content = operation["requestBody"]["content"]
    assert set(content) == {"application/sparql-query", "application/json"}
    assert {"400", "401", "415", "502", "504"} <= set(operation["responses"])


def test_graphdb_evaluation_error_maps_to_400(client, graphdb):
    message = "Query evaluation error: Unknown function 'http://example.org/nofn#nope'"
    graphdb.response = httpx.Response(500, text=message)
    response = post_raw(client, SELECT)
    assert response.status_code == 400
    assert response.json()["error"] == "SparqlQueryRejectedError"
    assert response.json()["detail"] == message


def test_graphdb_query_interrupted_maps_to_504(client, graphdb):
    graphdb.response = httpx.Response(503, text="Query interrupted: Query evaluation took too long")
    response = post_raw(client, SELECT)
    assert response.status_code == 504
    assert response.json()["error"] == "SparqlTimeoutError"
