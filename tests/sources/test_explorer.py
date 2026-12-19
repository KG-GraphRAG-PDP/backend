"""GraphDBExplorer against a respx-mocked GraphDB (EXPLORER_AND_KG_UPDATE §A8)."""

from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest
import respx

from app.core.errors import InvalidEntityIdentifierError, SparqlEndpointError
from app.sources.graphdb.explorer import GraphDBExplorer
from tests.conftest import ENDPOINT
from tests.sources.test_graphdb_connection import fake_graphdb

UU = "https://example.org/uu/ontology#"
DOC = "https://example.org/uu/data/2022/27/"
P46 = DOC + "pasal/46/ayat/1"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
SKOS = "http://www.w3.org/2004/02/skos/core#"
XSD_INT = "http://www.w3.org/2001/XMLSchema#integer"


def uri(value: str) -> dict:
    return {"type": "uri", "value": value}


def lit(value: str, *, lang: str | None = None, datatype: str | None = None) -> dict:
    term = {"type": "literal", "value": value}
    if lang:
        term["xml:lang"] = lang
    if datatype:
        term["datatype"] = datatype
    return term


def results(rows: list[dict]) -> dict:
    return {"head": {"vars": []}, "results": {"bindings": rows}}


def kind_of(query: str) -> str | None:
    if "COUNT(DISTINCT ?entity)" in query:
        return "count"
    if "GROUP_CONCAT" in query:
        return "list"
    if "?p ?o ." in query and "SELECT ?p" in query:
        return "outgoing"
    if "SELECT ?s" in query:
        return "incoming"
    return None


class FakeExplorerGraphDB:
    """Answers explorer queries with canned rows, records each request's query and params;
    anything else (startup checks) is answered like GraphDB by ``fake_graphdb``."""

    def __init__(self, **rows: list[dict]) -> None:
        self.rows = rows  # list=..., count=..., outgoing=..., incoming=...
        self.requests: list[dict[str, str]] = []
        self._fallback = fake_graphdb()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        kind = kind_of(form["query"])
        if kind is None:
            return self._fallback(request)
        self.requests.append({"kind": kind, **form})
        return httpx.Response(200, json=results(self.rows.get(kind, [])))

    def sent(self, kind: str) -> dict[str, str]:
        return next(r for r in self.requests if r["kind"] == kind)


def count_rows(n: int) -> list[dict]:
    return [{"total": lit(str(n), datatype=XSD_INT)}]


@pytest.fixture
def mock():
    with respx.mock(assert_all_called=False) as router:
        yield router


@pytest.fixture
def explorer(graphdb) -> GraphDBExplorer:
    return GraphDBExplorer(graphdb)


# -- list ---------------------------------------------------------------------------------------


async def test_list_groups_types_and_keeps_unlabelled(mock, explorer):
    fake = FakeExplorerGraphDB(
        list=[
            {
                "entity": uri(UU + "PengendaliDataPribadi"),
                "label": lit("Pengendali Data Pribadi", lang="id"),
                "types": lit(f"{UU}Peran {UU}Aktor"),
            },
            {"entity": uri(DOC + "penjelasan/umum"), "types": lit(UU + "Penjelasan")},
        ],
        count=count_rows(676),
    )
    mock.post(ENDPOINT).mock(side_effect=fake)
    page = await explorer.list_entities(None, None, 50, 0)

    assert (page.total, page.limit, page.offset) == (676, 50, 0)
    first, second = page.items
    assert first.label == "Pengendali Data Pribadi"
    assert first.types == [UU + "Aktor", UU + "Peran"]  # one item, both types
    assert second.label is None
    assert second.types == [UU + "Penjelasan"]


async def test_list_sends_infer_false_and_filters(mock, explorer):
    fake = FakeExplorerGraphDB(list=[], count=count_rows(0))
    mock.post(ENDPOINT).mock(side_effect=fake)
    page = await explorer.list_entities(' pengendali"\n', "uu:Kewajiban", 10, 20)

    assert page.total == 0 and page.items == []
    for kind in ("list", "count"):
        sent = fake.sent(kind)
        assert sent["infer"] == "false"
        assert f"?entity a <{UU}Kewajiban> ." in sent["query"]
        assert 'LCASE("pengendali\\"")' in sent["query"]  # escaped, newline stripped
    assert fake.sent("list")["query"].rstrip().endswith("LIMIT 10 OFFSET 20")


async def test_list_rejects_bad_type_without_querying(mock, explorer):
    route = mock.post(ENDPOINT)
    with pytest.raises(InvalidEntityIdentifierError):
        await explorer.list_entities(None, "javascript:alert(1)", 50, 0)
    assert route.call_count == 0


async def test_list_propagates_graphdb_errors(mock, explorer):
    mock.post(ENDPOINT).mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(SparqlEndpointError):
        await explorer.list_entities(None, None, 50, 0)


# -- detail -------------------------------------------------------------------------------------

OUTGOING = [
    {"p": uri(RDF_TYPE), "o": uri(UU + "Ayat"), "oLabel": lit("Ayat", lang="id")},
    {"p": uri(RDFS_LABEL), "o": lit("ayat (1)", lang="id")},
    {
        "p": uri(UU + "has_part"),
        "pLabel": lit("memiliki bagian", lang="id"),
        "o": uri(P46 + "/huruf/a"),
        "oLabel": lit("huruf a", lang="id"),
    },
    {
        "p": uri(UU + "has_part"),
        "pLabel": lit("memiliki bagian", lang="id"),
        "o": uri(P46 + "/huruf/b"),
        "oLabel": lit("huruf b", lang="id"),
    },
    {
        "p": uri(UU + "penjelasan"),
        "pLabel": lit("penjelasan", lang="id"),
        "o": uri(DOC + "penjelasan/pasal/46/ayat/1"),  # unlabelled node
    },
    {"p": uri(UU + "teks"), "pLabel": lit("teks"), "o": lit("Dalam hal ...", lang="id")},
    {"p": uri(UU + "urutan"), "pLabel": lit("urutan"), "o": lit("1", datatype=XSD_INT)},
    {"p": uri(UU + "catatan"), "o": {"type": "bnode", "value": "b0"}},
]
INCOMING = [
    {
        "s": uri(DOC + "pasal/46/ayat/2"),
        "sLabel": lit("ayat (2)", lang="id"),
        "p": uri(UU + "refers_to"),
        "pLabel": lit("merujuk ke", lang="id"),
    },
    {
        "s": uri(DOC + "pasal/57/ayat/1"),
        "sLabel": lit("ayat (1)", lang="id"),
        "p": uri(UU + "refers_to"),
        "pLabel": lit("merujuk ke", lang="id"),
    },
    {"s": uri(DOC + "penjelasan/pasal/46/ayat/1"), "p": uri(UU + "menjelaskan")},
]


async def test_detail_groups_outgoing_and_incoming(mock, explorer):
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(outgoing=OUTGOING, incoming=INCOMING))
    detail = await explorer.get_entity("doc:pasal/46/ayat/1")

    assert detail.uri == P46
    assert detail.label == "ayat (1)"
    assert [(t.uri, t.label) for t in detail.types] == [(UU + "Ayat", "Ayat")]
    assert detail.inferred is False

    props = {p.property: p for p in detail.properties}
    assert list(props) == [  # query order kept
        RDF_TYPE,
        RDFS_LABEL,
        UU + "has_part",
        UU + "penjelasan",
        UU + "teks",
        UU + "urutan",
        UU + "catatan",
    ]
    assert props[RDF_TYPE].property_label == "rdf:type"  # prefixed-name fallback
    assert props[RDFS_LABEL].property_label == "rdfs:label"
    assert props[UU + "has_part"].property_label == "memiliki bagian"
    assert [v.label for v in props[UU + "has_part"].values] == ["huruf a", "huruf b"]
    assert props[UU + "catatan"].property_label == "uu:catatan"
    assert props[UU + "penjelasan"].values[0].label == "doc:penjelasan/pasal/46/ayat/1"

    teks = props[UU + "teks"].values[0]
    assert (teks.type, teks.lang, teks.datatype, teks.label) == ("literal", "id", None, None)
    urutan = props[UU + "urutan"].values[0]
    assert (urutan.value, urutan.datatype, urutan.lang) == ("1", XSD_INT, None)
    bnode = props[UU + "catatan"].values[0]
    assert (bnode.type, bnode.value, bnode.label) == ("bnode", "b0", None)

    incoming = {g.property: g for g in detail.referenced_by}
    refs = incoming[UU + "refers_to"]
    assert refs.property_label == "merujuk ke"
    assert [(s.uri, s.label) for s in refs.subjects] == [
        (DOC + "pasal/46/ayat/2", "ayat (2)"),
        (DOC + "pasal/57/ayat/1", "ayat (1)"),
    ]
    assert incoming[UU + "menjelaskan"].subjects[0].label == "doc:penjelasan/pasal/46/ayat/1"
    assert detail.referenced_by_truncated is False


async def test_detail_label_prefers_rdfs_label_then_pref_label(mock, explorer):
    concept = DOC + "konsep/data-pribadi"
    both = [
        {"p": uri(SKOS + "prefLabel"), "o": lit("Data Pribadi (pref)", lang="id")},
        {"p": uri(RDFS_LABEL), "o": lit("Data Pribadi", lang="id")},
    ]
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(outgoing=both))
    assert (await explorer.get_entity(concept)).label == "Data Pribadi"

    only_pref = both[:1]
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(outgoing=only_pref))
    assert (await explorer.get_entity(concept)).label == "Data Pribadi (pref)"

    unlabelled = [{"p": uri(RDF_TYPE), "o": uri(UU + "Penjelasan")}]
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(outgoing=unlabelled))
    detail = await explorer.get_entity(DOC + "penjelasan/umum")
    assert detail.label is None
    assert detail.types[0].label == "uu:Penjelasan"  # unlabelled class: prefixed name


async def test_detail_truncates_incoming_at_500(mock, explorer):
    rows = [
        {"s": uri(f"{DOC}pasal/{i}"), "p": uri(RDF_TYPE)} for i in range(501)
    ]  # the query asks for 501 rows to detect truncation
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(incoming=rows))
    detail = await explorer.get_entity("uu:Pasal")
    assert detail.referenced_by_truncated is True
    assert sum(len(g.subjects) for g in detail.referenced_by) == 500
    assert detail.properties == []

    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB(incoming=rows[:500]))
    detail = await explorer.get_entity("uu:Pasal")
    assert detail.referenced_by_truncated is False
    assert sum(len(g.subjects) for g in detail.referenced_by) == 500


@pytest.mark.parametrize(("inferred", "sent"), [(False, "false"), (True, "true")])
async def test_detail_infer_follows_the_flag(mock, explorer, inferred, sent):
    fake = FakeExplorerGraphDB(outgoing=OUTGOING, incoming=INCOMING)
    mock.post(ENDPOINT).mock(side_effect=fake)
    detail = await explorer.get_entity(P46, inferred=inferred)
    assert detail.inferred is inferred
    assert fake.sent("outgoing")["infer"] == sent
    assert fake.sent("incoming")["infer"] == sent
    assert f"<{P46}> ?p ?o ." in fake.sent("outgoing")["query"]


async def test_detail_unknown_entity_is_none(mock, explorer):
    mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB())
    assert await explorer.get_entity(DOC + "pasal/999") is None


async def test_detail_rejects_bad_uri_without_querying(mock, explorer):
    route = mock.post(ENDPOINT)
    with pytest.raises(InvalidEntityIdentifierError):
        await explorer.get_entity("https://x> } ; DROP ALL #")
    assert route.call_count == 0
