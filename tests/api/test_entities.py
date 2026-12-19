"""GET /api/v1/entities and /api/v1/entities/detail through the app, GraphDB mocked."""

from __future__ import annotations

from urllib.parse import quote

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import ENDPOINT, make_settings
from tests.sources.test_explorer import (
    DOC,
    INCOMING,
    OUTGOING,
    P46,
    UU,
    FakeExplorerGraphDB,
    count_rows,
    lit,
    uri,
)

LIST_ROWS = [
    {
        "entity": uri(DOC + "konsep/pengendali-data-pribadi"),
        "label": lit("Pengendali Data Pribadi", lang="id"),
        "types": lit("http://www.w3.org/2004/02/skos/core#Concept"),
    },
    {
        "entity": uri(UU + "PengendaliDataPribadi"),
        "label": lit("Pengendali Data Pribadi", lang="id"),
        "types": lit(f"{UU}Aktor {UU}Peran"),
    },
]


@pytest.fixture
def fake():
    return FakeExplorerGraphDB(
        list=LIST_ROWS, count=count_rows(2), outgoing=OUTGOING, incoming=INCOMING
    )


@pytest.fixture
def client(fake):
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ENDPOINT).mock(side_effect=fake)
        with TestClient(create_app(make_settings())) as test_client:
            yield test_client


def test_list(client, fake):
    response = client.get("/api/v1/entities", params={"q": "pengendali", "limit": 10})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["total"], body["limit"], body["offset"]) == (2, 10, 0)
    assert body["items"][1] == {
        "uri": UU + "PengendaliDataPribadi",
        "label": "Pengendali Data Pribadi",
        "types": [UU + "Aktor", UU + "Peran"],
    }
    assert 'LCASE("pengendali")' in fake.sent("list")["query"]


def test_list_defaults_and_type_filter(client, fake):
    body = client.get("/api/v1/entities", params={"type": "skos:Concept"}).json()
    assert (body["limit"], body["offset"]) == (50, 0)
    assert "?entity a <http://www.w3.org/2004/02/skos/core#Concept> ." in fake.sent("list")["query"]


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": 201},
        {"limit": "ten"},
        {"offset": -1},
        {"q": "x" * 101},
        {"type": "x" * 501},
    ],
)
def test_list_validation_422(client, params):
    assert client.get("/api/v1/entities", params=params).status_code == 422


@pytest.mark.parametrize("bad", ["javascript:alert(1)", "Pasal", "foo:bar", "https://x/a b"])
def test_list_bad_type_400(client, bad):
    response = client.get("/api/v1/entities", params={"type": bad})
    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "InvalidEntityIdentifierError"
    assert body["request_id"]


def test_detail(client, fake):
    response = client.get(f"/api/v1/entities/detail?uri={quote(P46, safe='')}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["uri"] == P46
    assert body["label"] == "ayat (1)"
    assert body["types"] == [{"uri": UU + "Ayat", "label": "Ayat"}]
    assert body["inferred"] is False
    has_part = next(p for p in body["properties"] if p["property"] == UU + "has_part")
    assert has_part["property_label"] == "memiliki bagian"
    assert [v["value"] for v in has_part["values"]] == [P46 + "/huruf/a", P46 + "/huruf/b"]
    teks = next(p for p in body["properties"] if p["property"] == UU + "teks")["values"][0]
    assert teks == {
        "type": "literal",
        "value": "Dalam hal ...",
        "lang": "id",
        "datatype": None,
        "label": None,
    }
    refers = next(g for g in body["referenced_by"] if g["property"] == UU + "refers_to")
    assert [s["uri"] for s in refers["subjects"]] == [
        DOC + "pasal/46/ayat/2",
        DOC + "pasal/57/ayat/1",
    ]
    assert body["referenced_by_truncated"] is False
    assert fake.sent("outgoing")["infer"] == "false"


def test_detail_inferred_and_prefixed_name(client, fake):
    response = client.get(
        "/api/v1/entities/detail", params={"uri": "doc:pasal/46/ayat/1", "inferred": "true"}
    )
    assert response.status_code == 200
    assert response.json()["inferred"] is True
    assert fake.sent("outgoing")["infer"] == "true"


def test_detail_fragment_iri_survives_encoding(client, fake):
    response = client.get("/api/v1/entities/detail", params={"uri": UU + "Kewajiban"})
    assert response.status_code == 200
    assert f"<{UU}Kewajiban> ?p ?o ." in fake.sent("outgoing")["query"]


def test_detail_unknown_entity_404():
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB())  # no rows
        with TestClient(create_app(make_settings())) as client:
            response = client.get("/api/v1/entities/detail", params={"uri": DOC + "pasal/999"})
    assert response.status_code == 404
    assert response.json()["error"] == "EntityNotFoundError"


@pytest.mark.parametrize(
    "params",
    [{"uri": "not an iri"}, {"uri": "javascript:x"}, {"uri": 'https://x/"'}],
)
def test_detail_bad_uri_400(client, params):
    response = client.get("/api/v1/entities/detail", params=params)
    assert response.status_code == 400
    assert response.json()["error"] == "InvalidEntityIdentifierError"


@pytest.mark.parametrize("params", [{}, {"uri": "https://x/" + "a" * 500}])
def test_detail_validation_422(client, params):
    assert client.get("/api/v1/entities/detail", params=params).status_code == 422


@pytest.mark.parametrize(
    ("failure", "status"),
    [(httpx.ConnectError("refused"), 502), (httpx.ReadTimeout("slow"), 504)],
)
def test_graphdb_failures_map_to_502_and_504(failure, status):
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(ENDPOINT).mock(side_effect=FakeExplorerGraphDB())
        with TestClient(create_app(make_settings())) as client:
            route.mock(side_effect=failure)
            assert client.get("/api/v1/entities").status_code == status
            response = client.get("/api/v1/entities/detail", params={"uri": P46})
            assert response.status_code == status
