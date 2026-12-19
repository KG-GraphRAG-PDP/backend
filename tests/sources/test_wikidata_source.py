"""WikidataSource: fixed queries, entity card, cache with last-good-card fallback.

Fixtures in ``fixtures/`` are real WDQS responses for Q129566676 (recorded 2026-12-19).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from rdflib.plugins.sparql import prepareQuery

from app.core.config import Settings, WikidataSettings
from app.core.errors import SparqlEndpointError
from app.pipeline.models import SourceTask
from app.sources.wikidata.source import (
    WikidataSource,
    build_card_items,
    build_wikidata_client,
    load_query,
)
from app.sparql.results import parse_select_json

FIXTURES = Path(__file__).parent / "fixtures"
WDQS = "https://wdqs.test/sparql"
USER_AGENT = "UU-PDP-GraphRAG-tests/0.2 (contact: tests@example.org)"
ENTITY = "Q129566676"
ENTITY_IRI = f"http://www.wikidata.org/entity/{ENTITY}"
TASK = SourceTask(source="wikidata", sub_question="Kapan UU PDP disahkan?")


def fixture(name: str) -> dict:
    return json.loads((FIXTURES / f"wikidata_entity_{name}.json").read_text(encoding="utf-8"))


def wdqs_ok(request: httpx.Request) -> httpx.Response:
    """Answer like WDQS: the statements query or the labels query."""
    query = parse_qs(request.content.decode())["query"][0]
    name = "statements" if "wikibase:claim" in query else "labels"
    return httpx.Response(200, json=fixture(name))


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def wdqs():
    with respx.mock(assert_all_called=False) as mock:
        yield mock.post(WDQS)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_source(http, clock):
    def make(**kwargs) -> WikidataSource:
        settings = Settings(
            _env_file=None, wikidata=WikidataSettings(endpoint=WDQS, user_agent=USER_AGENT)
        )
        kwargs.setdefault("cache_ttl_s", 3600)
        kwargs.setdefault("retry_after_s", 60)
        return WikidataSource(build_wikidata_client(settings, http), clock=clock, **kwargs)

    return make


# -- queries ------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["entity_statements", "entity_labels"])
def test_queries_substitute_entity_and_parse(name):
    query = load_query(name, ENTITY)
    assert f"wd:{ENTITY}" in query
    assert "__ENTITY__" not in query
    prepareQuery(query)  # valid SPARQL


@pytest.mark.parametrize("bad", ["", "P31", "Q12 } ; DROP ALL", "q42", "Q42\n"])
def test_load_query_rejects_non_item_ids(bad):
    with pytest.raises(ValueError):
        load_query("entity_statements", bad)


def test_client_requires_user_agent(http):
    settings = Settings(_env_file=None, wikidata=WikidataSettings(endpoint=WDQS))
    with pytest.raises(ValueError, match="WIKIDATA__USER_AGENT"):
        build_wikidata_client(settings, http)


# -- card -------------------------------------------------------------------------------------


def card_items():
    return build_card_items(
        ENTITY,
        parse_select_json(fixture("statements")),
        parse_select_json(fixture("labels")),
    )


def test_card_has_one_item_per_statement_plus_names():
    items = card_items()
    props = [item.data.get("property") for item in items]
    # P31, P577, P953 x3, P996, P1001, P1891, P7588, P7589, then the labels item (no property)
    assert props == [
        "P31",
        "P577",
        "P953",
        "P953",
        "P953",
        "P996",
        "P1001",
        "P1891",
        "P7588",
        "P7589",
        None,
    ]
    assert all(item.source == "wikidata" for item in items)
    assert all(item.ref_id == "" for item in items)  # assigned later by the retriever


def test_card_item_values_and_qualifiers():
    by_prop = {}
    for item in card_items():
        by_prop.setdefault(item.data.get("property"), []).append(item)

    signatory = by_prop["P1891"][0]
    assert signatory.text == "penanda tangan: Joko Widodo (Q3318231) (pada waktu: 2022-10-17)"
    assert signatory.uri == "http://www.wikidata.org/entity/Q3318231"  # the value's item
    assert signatory.label == "Wikidata: penanda tangan"
    assert signatory.data["P585"] == "2022-10-17"

    effective = by_prop["P7588"][0]
    assert effective.text == "tanggal mulai berlaku: 2022-10-17"
    assert effective.uri == ENTITY_IRI  # literal value -> the law itself

    official = [i for i in by_prop["P953"] if "peraturan.go.id/id/" in i.text][0]
    assert "https://peraturan.go.id/files/Salinan+UU+Nomor+27+Tahun+2022.pdf" in official.text
    assert official.data["P4945"].endswith(".pdf")

    jdihn = [i for i in by_prop["P953"] if "jdihn" in i.text][0]
    assert jdihn.data["P4945"].count("|") == 1  # two download URLs on one statement


def test_card_names_item():
    names = card_items()[-1]
    assert names.uri == ENTITY_IRI
    assert names.text.startswith("label (en): Law of the Republic of Indonesia Number 27 of 2022")
    assert "alias (en): UU 27/2022" in names.text
    assert "sitelink: https://id.wikisource.org/wiki/" in names.text


def test_card_without_statements_is_an_error():
    with pytest.raises(ValueError, match="no statements"):
        build_card_items(ENTITY, [], parse_select_json(fixture("labels")))


# -- retrieval and cache ------------------------------------------------------------------------


async def test_retrieve_returns_whole_card_and_sends_user_agent(wdqs, make_source):
    wdqs.mock(side_effect=wdqs_ok)
    result = await make_source().retrieve(TASK)

    assert result.error is None and result.warning is None
    assert len(result.items) == 11
    assert result.sparql is not None and "wikibase:claim" in result.sparql
    assert result.rows and all(isinstance(v, str) for row in result.rows for v in row.values())
    assert wdqs.call_count == 2  # statements + labels
    for call in wdqs.calls:
        assert call.request.headers["user-agent"] == USER_AGENT
        assert call.request.headers["accept"] == "application/sparql-results+json"


async def test_cache_hit_does_not_query_again(wdqs, make_source, clock):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source()
    await source.retrieve(TASK)
    clock.now += 3599
    await source.retrieve(TASK)
    assert wdqs.call_count == 2


async def test_cache_expiry_refreshes(wdqs, make_source, clock):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source()
    await source.retrieve(TASK)
    clock.now += 3600
    result = await source.retrieve(TASK)
    assert wdqs.call_count == 4
    assert result.warning is None


async def test_returned_items_are_copies(wdqs, make_source):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source()
    first = await source.retrieve(TASK)
    first.items[0].ref_id = "W1"
    first.items[0].text = "changed"
    second = await source.retrieve(TASK)
    assert second.items[0].ref_id == ""
    assert second.items[0].text != "changed"


async def test_concurrent_requests_fetch_once(wdqs, make_source):
    async def slow(request):
        await asyncio.sleep(0.05)
        return wdqs_ok(request)

    wdqs.mock(side_effect=slow)
    source = make_source()
    results = await asyncio.gather(*(source.retrieve(TASK) for _ in range(5)))
    assert wdqs.call_count == 2
    assert all(len(r.items) == 11 for r in results)


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ConnectError("connection refused"),
        httpx.ReadTimeout("timed out"),
        httpx.Response(503, text="Service Unavailable"),
        httpx.Response(429, text="Too Many Requests"),
        httpx.Response(200, text="<html>not json</html>"),
        httpx.Response(200, json={"head": {"vars": []}, "results": {"bindings": []}}),  # empty
    ],
    ids=["connect", "timeout", "5xx", "429", "bad-json", "no-statements"],
)
async def test_refresh_failure_serves_last_good_card(wdqs, make_source, clock, failure):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source()
    good = await source.retrieve(TASK)

    clock.now += 3600  # expired
    wdqs.mock(side_effect=failure)
    stale = await source.retrieve(TASK)

    assert stale.error is None
    assert [i.text for i in stale.items] == [i.text for i in good.items]
    assert stale.rows == good.rows
    assert stale.warning is not None
    assert stale.warning.startswith("Wikidata refresh failed")
    assert "serving the last good card" in stale.warning
    assert await source.status() == "stale"
    assert await source.health() is True


async def test_no_retry_storm_after_failure(wdqs, make_source, clock):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source(retry_after_s=60)
    await source.retrieve(TASK)
    clock.now += 3600
    wdqs.mock(side_effect=httpx.ConnectError("down"))
    await source.retrieve(TASK)
    calls_after_failure = wdqs.call_count

    clock.now += 59  # inside the back-off window: stale card, no request
    result = await source.retrieve(TASK)
    assert result.warning is not None
    assert wdqs.call_count == calls_after_failure

    clock.now += 1  # back-off over: try again, and recover
    wdqs.mock(side_effect=wdqs_ok)
    result = await source.retrieve(TASK)
    assert result.warning is None
    assert wdqs.call_count == calls_after_failure + 2
    assert await source.status() == "ok"


async def test_failure_without_any_card_is_a_source_error(wdqs, make_source, clock):
    wdqs.mock(side_effect=httpx.ConnectError("connection refused"))
    source = make_source()

    with pytest.raises(SparqlEndpointError):
        await source.startup()
    result = await source.retrieve(TASK)  # still in back-off: no new request
    assert result.items == []
    assert "Wikidata unavailable and no cached card yet" in result.error
    assert "connection refused" in result.error
    assert await source.status() == "down"
    assert await source.health() is False

    clock.now += 60  # recovers lazily once Wikidata is back
    wdqs.mock(side_effect=wdqs_ok)
    result = await source.retrieve(TASK)
    assert result.error is None and len(result.items) == 11


async def test_startup_fetches_card(wdqs, make_source):
    wdqs.mock(side_effect=wdqs_ok)
    source = make_source()
    await source.startup()
    await source.retrieve(TASK)
    assert wdqs.call_count == 2  # served from the card fetched at startup
