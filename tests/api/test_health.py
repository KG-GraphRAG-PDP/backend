from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import ENDPOINT, make_settings
from tests.sources.test_graphdb_connection import fake_graphdb


@pytest.fixture
def gdb_mock():
    # respx patches httpcore only, so TestClient's in-process transport is unaffected.
    with respx.mock(assert_all_called=False) as mock:
        yield mock


def test_health_ok(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=fake_graphdb())
    with TestClient(create_app(make_settings())) as client:
        assert client.app.state.graphdb_status.ok  # startup check ran
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "graphdb": "ok"}


def test_health_degraded_when_graphdb_down(gdb_mock):
    gdb_mock.post(ENDPOINT).mock(side_effect=httpx.ConnectError("connection refused"))
    with TestClient(create_app(make_settings())) as client:  # app still starts
        assert not client.app.state.graphdb_status.ok
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "degraded", "graphdb": "down"}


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
