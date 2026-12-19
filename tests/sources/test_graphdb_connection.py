from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import respx
from rdflib.plugins.sparql import prepareQuery

from app.sources.graphdb.connection import (
    ASK_NONEMPTY,
    ASK_UU_PDP,
    COUNT_TRIPLES,
    LINKED_WIKIDATA_QUERY,
    check_graphdb,
    linked_wikidata_entity,
    load_ontology_query,
)
from tests.conftest import ENDPOINT

ONTOLOGY_QUERY = load_ontology_query()
SCHEMA_TTL = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix uu:   <https://example.org/uu/ontology#> .
uu:Kewajiban a owl:Class ; rdfs:label "Kewajiban"@id ; rdfs:subClassOf uu:Norma .
uu:Norma a owl:Class ; rdfs:label "Norma"@id .
"""


def count_json(n: int) -> dict:
    datatype = "http://www.w3.org/2001/XMLSchema#integer"
    return {
        "head": {"vars": ["n"]},
        "results": {
            "bindings": [{"n": {"type": "literal", "value": str(n), "datatype": datatype}}]
        },
    }


def fake_graphdb(
    *,
    nonempty: bool = True,
    count: int = 12345,
    uu_loaded: bool = True,
    ontology: httpx.Response | None = None,
    wikidata_link: str | None = None,
):
    """respx side effect that answers each check's query like GraphDB would."""

    def handler(request: httpx.Request) -> httpx.Response:
        query = parse_qs(request.content.decode())["query"][0]
        if query == ASK_NONEMPTY:
            return httpx.Response(200, json={"head": {}, "boolean": nonempty})
        if query == COUNT_TRIPLES:
            return httpx.Response(200, json=count_json(count))
        if query == ASK_UU_PDP:
            return httpx.Response(200, json={"head": {}, "boolean": uu_loaded})
        if query == LINKED_WIKIDATA_QUERY:
            bindings = [{"wd": {"type": "uri", "value": wikidata_link}}] if wikidata_link else []
            return httpx.Response(
                200, json={"head": {"vars": ["wd"]}, "results": {"bindings": bindings}}
            )
        if query == ONTOLOGY_QUERY:
            return ontology or httpx.Response(
                200, text=SCHEMA_TTL, headers={"content-type": "text/turtle"}
            )
        return httpx.Response(400, text=f"unexpected query: {query}")

    return handler


def by_name(status):
    return {check.name: check for check in status.checks}


def test_ontology_query_is_valid_sparql():
    assert prepareQuery(ONTOLOGY_QUERY).algebra.name == "ConstructQuery"


@respx.mock
async def test_all_checks_pass(graphdb):
    respx.post(ENDPOINT).mock(side_effect=fake_graphdb())
    status = await check_graphdb(graphdb, ONTOLOGY_QUERY)

    assert status.ok
    assert status.endpoint == ENDPOINT
    checks = by_name(status)
    assert list(checks) == ["reachable", "triple_count", "uu_pdp_loaded", "ontology_schema"]
    assert checks["reachable"].value is True
    assert checks["triple_count"].value == 12345
    assert checks["uu_pdp_loaded"].value is True
    assert checks["ontology_schema"].value == 5
    assert all(c.error is None and c.elapsed_ms >= 0 for c in status.checks)
    assert status.to_dict()["ok"] is True


@respx.mock
async def test_one_failing_check_still_runs_the_rest(graphdb):
    ontology_error = httpx.Response(400, text="MALFORMED QUERY")
    route = respx.post(ENDPOINT).mock(side_effect=fake_graphdb(ontology=ontology_error))
    status = await check_graphdb(graphdb, ONTOLOGY_QUERY)

    assert not status.ok
    assert route.call_count == 4
    checks = by_name(status)
    assert not checks["ontology_schema"].ok
    assert "SparqlQueryRejectedError" in checks["ontology_schema"].error
    assert "MALFORMED QUERY" in checks["ontology_schema"].error
    assert checks["reachable"].ok and checks["triple_count"].ok and checks["uu_pdp_loaded"].ok


@respx.mock
async def test_uu_pdp_missing_fails_only_that_check(graphdb):
    respx.post(ENDPOINT).mock(side_effect=fake_graphdb(uu_loaded=False))
    status = await check_graphdb(graphdb, ONTOLOGY_QUERY)
    checks = by_name(status)
    assert not status.ok
    assert not checks["uu_pdp_loaded"].ok
    assert checks["uu_pdp_loaded"].value is False
    assert sum(c.ok for c in status.checks) == 3


@respx.mock
async def test_empty_repository_fails_check_a(graphdb):
    empty = httpx.Response(200, text="", headers={"content-type": "text/turtle"})
    respx.post(ENDPOINT).mock(
        side_effect=fake_graphdb(nonempty=False, count=0, uu_loaded=False, ontology=empty)
    )
    status = await check_graphdb(graphdb, ONTOLOGY_QUERY)
    checks = by_name(status)
    assert not status.ok
    assert not checks["reachable"].ok
    assert checks["reachable"].value is False
    assert checks["reachable"].error == "repository is empty"
    assert not any(c.ok for c in status.checks)


@respx.mock
async def test_unreachable_endpoint_reports_every_check(graphdb):
    respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("connection refused"))
    status = await check_graphdb(graphdb, ONTOLOGY_QUERY)
    assert not status.ok
    assert len(status.checks) == 4
    assert all("SparqlEndpointError" in c.error for c in status.checks)


async def test_linked_wikidata_entity(graphdb):
    with respx.mock:
        respx.post(ENDPOINT).mock(
            side_effect=fake_graphdb(wikidata_link="http://www.wikidata.org/entity/Q129566676")
        )
        assert await linked_wikidata_entity(graphdb) == "Q129566676"


async def test_linked_wikidata_entity_missing(graphdb):
    with respx.mock:
        respx.post(ENDPOINT).mock(side_effect=fake_graphdb())
        assert await linked_wikidata_entity(graphdb) is None


async def test_linked_wikidata_entity_rejects_malformed_ids(graphdb):
    with respx.mock:
        respx.post(ENDPOINT).mock(
            side_effect=fake_graphdb(wikidata_link="http://www.wikidata.org/entity/Q1 } DROP")
        )
        assert await linked_wikidata_entity(graphdb) is None


async def test_linked_wikidata_entity_graphdb_down(graphdb):
    with respx.mock:
        respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("refused"))
        assert await linked_wikidata_entity(graphdb) is None


def test_linked_wikidata_query_is_valid_sparql():
    prepareQuery(LINKED_WIKIDATA_QUERY)
