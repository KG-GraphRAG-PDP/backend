from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.core.config import WikidataSettings
from app.main import create_app
from tests.conftest import ENDPOINT, make_settings
from tests.sources.test_graphdb_connection import fake_graphdb
from tests.sources.test_wikidata_source import USER_AGENT, WDQS, wdqs_ok


def with_wikidata(**overrides):
    settings = make_settings()
    settings.wikidata = WikidataSettings(endpoint=WDQS, user_agent=USER_AGENT, **overrides)
    return settings


@pytest.fixture
def gdb_mock():
    # respx patches httpcore only, so TestClient's in-process transport is unaffected.
    with respx.mock(assert_all_called=False) as mock:
        yield mock


def test_health_ok(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    wdqs = gdb_mock.post(WDQS).mock(side_effect=wdqs_ok)
    with TestClient(create_app(with_wikidata())) as client:
        assert client.app.state.graphdb_status.ok  # startup check ran
        assert wdqs.call_count == 2  # card fetched at startup
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "graphdb": "ok", "wikidata": "ok"}
    assert wdqs.call_count == 2  # /health used the cached card


def test_health_degraded_when_graphdb_down(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=httpx.ConnectError("connection refused"))
    gdb_mock.post(WDQS).mock(side_effect=wdqs_ok)
    with TestClient(create_app(with_wikidata())) as client:  # app still starts
        assert not client.app.state.graphdb_status.ok
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "graphdb": "down", "wikidata": "ok"}


def test_health_wikidata_disabled_without_user_agent(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    with TestClient(create_app(make_settings())) as client:
        errors = client.app.state.startup_errors
        response = client.get("/health")
    assert "wikidata: disabled, WIKIDATA__USER_AGENT is not set" in errors
    assert response.json() == {"status": "degraded", "graphdb": "ok", "wikidata": "disabled"}


def test_health_wikidata_down_at_startup(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    gdb_mock.post(WDQS).mock(side_effect=httpx.ConnectError("connection refused"))
    with TestClient(create_app(with_wikidata())) as client:  # app still starts
        errors = client.app.state.startup_errors
        response = client.get("/health")
    assert any(e.startswith("wikidata: ") and "connection refused" in e for e in errors)
    assert response.json() == {"status": "degraded", "graphdb": "ok", "wikidata": "down"}


def test_health_wikidata_stale_after_failed_refresh(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    wdqs = gdb_mock.post(WDQS).mock(side_effect=wdqs_ok)
    # TTL 0: every use is a refresh, so the failing endpoint is noticed immediately.
    with TestClient(create_app(with_wikidata(cache_ttl_s=0))) as client:
        wdqs.mock(side_effect=httpx.ConnectError("connection refused"))
        response = client.get("/health")
    assert response.json() == {"status": "degraded", "graphdb": "ok", "wikidata": "stale"}


def test_health_graphdb_full_status(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    with TestClient(create_app(make_settings())) as client:
        response = client.get("/health/graphdb")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["endpoint"] == ENDPOINT
    assert [c["name"] for c in body["checks"]] == [
        "reachable",
        "triple_count",
        "uu_pdp_loaded",
        "ontology_schema",
    ]
    assert {c["name"]: c["value"] for c in body["checks"]}["triple_count"] == 12345


def test_health_graphdb_reports_failures(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb(uu_loaded=False))
    with TestClient(create_app(make_settings())) as client:
        response = client.get("/health/graphdb")
        assert client.app.state.graphdb_status.ok is False  # refreshed by the route
    body = response.json()
    assert response.status_code == 200
    assert body["ok"] is False
    failed = [c for c in body["checks"] if not c["ok"]]
    assert [c["name"] for c in failed] == ["uu_pdp_loaded"]


def test_wikidata_item_comes_from_graphdb_link(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(
        side_effect=fake_graphdb(wikidata_link="http://www.wikidata.org/entity/Q42")
    )
    wdqs = gdb_mock.post(WDQS).mock(side_effect=wdqs_ok)
    with TestClient(create_app(with_wikidata())) as client:  # setting says Q129566676
        assert client.app.state.wikidata_source.entity == "Q42"
    assert all("wd:Q42" in call.request.content.decode().replace("%3A", ":") for call in wdqs.calls)


def test_wikidata_item_falls_back_to_setting(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())  # no link in the graph
    gdb_mock.post(WDQS).mock(side_effect=wdqs_ok)
    with TestClient(create_app(with_wikidata())) as client:
        assert client.app.state.wikidata_source.entity == "Q129566676"
