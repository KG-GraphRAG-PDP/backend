from __future__ import annotations

import base64
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from app.core.errors import SparqlEndpointError, SparqlQueryRejectedError, SparqlTimeoutError
from app.sparql.graphdb import build_graphdb_client
from app.sparql.results import Term
from tests.conftest import ENDPOINT, make_settings

SELECT_JSON = {
    "head": {"vars": ["s", "label"]},
    "results": {
        "bindings": [
            {
                "s": {"type": "uri", "value": "https://example.org/uu/ontology#Kewajiban"},
                "label": {"type": "literal", "value": "Kewajiban", "xml:lang": "id"},
            }
        ]
    },
}
TURTLE = (
    "<https://example.org/uu/ontology#Hak> "
    "<http://www.w3.org/2000/01/rdf-schema#label> \"Hak\"@id .\n"
)


def form(request: httpx.Request) -> dict[str, str]:
    return {k: v[0] for k, v in parse_qs(request.content.decode()).items()}


@respx.mock
async def test_select_parses_rows(graphdb):
    route = respx.post(ENDPOINT).respond(json=SELECT_JSON)
    rows = await graphdb.select("SELECT ?s ?label WHERE { ?s ?p ?label }")
    assert rows == [
        {
            "s": Term("https://example.org/uu/ontology#Kewajiban", "uri"),
            "label": Term("Kewajiban", "literal", lang="id"),
        }
    ]
    request = route.calls.last.request
    assert request.headers["accept"] == "application/sparql-results+json"
    assert request.headers["content-type"] == "application/x-www-form-urlencoded"
    assert form(request)["query"] == "SELECT ?s ?label WHERE { ?s ?p ?label }"


@respx.mock
async def test_ask(graphdb):
    respx.post(ENDPOINT).respond(json={"head": {}, "boolean": True})
    assert await graphdb.ask() is True


@respx.mock
async def test_construct_turtle(graphdb):
    route = respx.post(ENDPOINT).respond(text=TURTLE, headers={"content-type": "text/turtle"})
    assert await graphdb.construct_turtle("CONSTRUCT WHERE { ?s ?p ?o }") == TURTLE
    assert route.calls.last.request.headers["accept"] == "text/turtle"


@respx.mock
async def test_infer_and_timeout_params_sent(graphdb):
    route = respx.post(ENDPOINT).respond(json={"boolean": True})
    await graphdb.ask()
    params = form(route.calls.last.request)
    assert params["infer"] == "true"
    assert params["timeout"] == "30"


async def test_http_timeout_is_query_timeout_plus_five(http):
    client = build_graphdb_client(make_settings(query_timeout_s=12), http)
    assert client._timeout_s == 17
    assert client._extra_params["timeout"] == "12"


@respx.mock
async def test_basic_auth_header_when_configured(http):
    client = build_graphdb_client(make_settings(username="reader", password="s3cret"), http)
    route = respx.post(ENDPOINT).respond(json={"boolean": True})
    await client.ask()
    expected = "Basic " + base64.b64encode(b"reader:s3cret").decode()
    assert route.calls.last.request.headers["authorization"] == expected


@respx.mock
async def test_no_auth_header_by_default(graphdb):
    route = respx.post(ENDPOINT).respond(json={"boolean": True})
    await graphdb.ask()
    assert "authorization" not in route.calls.last.request.headers


@respx.mock
async def test_400_raises_query_rejected_with_body(graphdb):
    body = 'MALFORMED QUERY: Encountered " "}" at line 1'
    respx.post(ENDPOINT).respond(400, text=body)
    with pytest.raises(SparqlQueryRejectedError) as excinfo:
        await graphdb.select("SELECT * WHERE { ?s ?p }")
    assert excinfo.value.status_code == 400
    assert excinfo.value.body == body


@respx.mock
async def test_503_raises_endpoint_error(graphdb):
    respx.post(ENDPOINT).respond(503, text="Service Unavailable")
    with pytest.raises(SparqlEndpointError, match="503"):
        await graphdb.ask()


@respx.mock
async def test_connect_error_raises_endpoint_error(graphdb):
    respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("connection refused"))
    with pytest.raises(SparqlEndpointError, match="unreachable"):
        await graphdb.ask()


@respx.mock
async def test_timeout_raises_timeout_error(graphdb):
    respx.post(ENDPOINT).mock(side_effect=httpx.ReadTimeout("timed out"))
    with pytest.raises(SparqlTimeoutError):
        await graphdb.ask()


@respx.mock
async def test_invalid_json_raises_endpoint_error(graphdb):
    respx.post(ENDPOINT).respond(200, text="<html>login</html>")
    with pytest.raises(SparqlEndpointError, match="invalid JSON"):
        await graphdb.select("SELECT * WHERE { ?s ?p ?o }")


@respx.mock
async def test_raw_does_not_raise_on_4xx(graphdb):
    respx.post(ENDPOINT).respond(400, text="bad")
    response = await graphdb.raw("SELECT", "application/sparql-results+json")
    assert response.status_code == 400


async def test_error_messages_never_contain_password(http):
    settings = make_settings(username="reader", password="s3cret")
    client = build_graphdb_client(settings, http)
    with respx.mock:
        respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("refused"))
        with pytest.raises(SparqlEndpointError) as excinfo:
            await client.ask()
    assert "s3cret" not in str(excinfo.value)
    assert "s3cret" not in repr(settings)
