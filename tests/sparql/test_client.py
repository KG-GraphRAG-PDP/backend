from __future__ import annotations

import base64
from urllib.parse import parse_qs

import httpx
import pytest
import respx

from app.core.errors import SparqlEndpointError, SparqlQueryRejectedError, SparqlTimeoutError
from app.sources.graphdb.connection import build_graphdb_client
from app.sparql.client import AsyncSparqlClient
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
    '<http://www.w3.org/2000/01/rdf-schema#label> "Hak"@id .\n'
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


GRAPHDB_EVAL_ERROR = "Query evaluation error: Unknown function 'http://example.org/nofn#nope'"
GRAPHDB_TIMEOUT = "Query interrupted: Query evaluation took too long"


@respx.mock
async def test_graphdb_evaluation_error_is_query_rejected(graphdb):
    respx.post(ENDPOINT).respond(500, text=GRAPHDB_EVAL_ERROR + "\n")
    with pytest.raises(SparqlQueryRejectedError) as excinfo:
        await graphdb.select("SELECT * WHERE { ?s ?p ?o }")
    assert excinfo.value.status_code == 500  # GraphDB's own status kept for diagnostics
    assert excinfo.value.body.strip() == GRAPHDB_EVAL_ERROR


@respx.mock
async def test_graphdb_query_interrupted_is_timeout(graphdb):
    respx.post(ENDPOINT).respond(503, text=GRAPHDB_TIMEOUT)
    with pytest.raises(SparqlTimeoutError, match="took too long"):
        await graphdb.select("SELECT * WHERE { ?s ?p ?o }")


@respx.mock
async def test_other_5xx_stays_endpoint_error(graphdb):
    respx.post(ENDPOINT).respond(500, text="java.lang.OutOfMemoryError: Java heap space")
    with pytest.raises(SparqlEndpointError, match="500"):
        await graphdb.ask()


@respx.mock
async def test_prefix_must_be_at_start(graphdb):
    # the phrase appearing elsewhere in a server error does not make it the query's fault
    respx.post(ENDPOINT).respond(500, text="Internal error while logging: Query evaluation error")
    with pytest.raises(SparqlEndpointError):
        await graphdb.ask()


@respx.mock
async def test_generic_client_without_prefixes_keeps_plain_5xx_mapping(http):
    client = AsyncSparqlClient(ENDPOINT, http=http)
    respx.post(ENDPOINT).respond(500, text=GRAPHDB_EVAL_ERROR)
    with pytest.raises(SparqlEndpointError):
        await client.ask()


@pytest.mark.parametrize(("infer", "sent"), [(None, "true"), (False, "false"), (True, "true")])
async def test_select_infer_overrides_default_per_call(graphdb, infer, sent):
    with respx.mock:
        route = respx.post(ENDPOINT).mock(
            return_value=httpx.Response(
                200, json={"head": {"vars": []}, "results": {"bindings": []}}
            )
        )
        await graphdb.select("SELECT * WHERE { ?s ?p ?o }", infer=infer)
    form = parse_qs(route.calls.last.request.content.decode())
    assert form["infer"] == [sent]
    assert form["timeout"] == ["30"]  # other default params kept
