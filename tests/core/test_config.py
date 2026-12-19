from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import GraphDBSettings, Settings, WikidataSettings


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:7200/repositories/uu-pdp",
        "https://graphdb.example.org/repositories/uu_pdp/",
        "http://host:7200/graphdb/repositories/uu-pdp",
    ],
)
def test_valid_endpoints(endpoint):
    assert GraphDBSettings(query_endpoint=endpoint).query_endpoint == endpoint.rstrip("/")


@pytest.mark.parametrize(
    "endpoint",
    [
        "http://localhost:7200/repositories/uu-pdp/statements",
        "http://localhost:7200/repositories/uu-pdp/statements/",
        "http://localhost:7200/sparql",
        "http://localhost:7200/repositories/",
        "localhost:7200/repositories/uu-pdp",
    ],
)
def test_invalid_endpoints(endpoint):
    with pytest.raises(ValidationError):
        GraphDBSettings(query_endpoint=endpoint)


def test_nested_env_vars(monkeypatch):
    monkeypatch.setenv("GRAPHDB__QUERY_ENDPOINT", "http://gdb:7200/repositories/x")
    monkeypatch.setenv("GRAPHDB__USERNAME", "reader")
    monkeypatch.setenv("GRAPHDB__PASSWORD", "s3cret")
    monkeypatch.setenv("GRAPHDB__QUERY_TIMEOUT_S", "10")
    monkeypatch.setenv("API__CORS_ORIGINS", '["http://a.test"]')
    settings = Settings(_env_file=None)
    assert settings.graphdb.query_endpoint == "http://gdb:7200/repositories/x"
    assert settings.graphdb.username == "reader"
    assert settings.graphdb.password.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(settings)
    assert settings.graphdb.query_timeout_s == 10
    assert settings.api.cors_origins == ["http://a.test"]


def test_blank_username_means_no_auth():
    assert GraphDBSettings(username="").username is None


def test_wikidata_defaults():
    cfg = Settings(_env_file=None).wikidata
    assert cfg.endpoint == "https://query.wikidata.org/sparql"
    assert cfg.entity == "Q129566676"
    assert cfg.user_agent is None
    assert (cfg.timeout_s, cfg.cache_ttl_s, cfg.retry_after_s) == (20, 21_600, 60)


def test_wikidata_env_vars(monkeypatch):
    monkeypatch.setenv("WIKIDATA__USER_AGENT", "  MyApp/1.0 (contact: me@example.org)  ")
    monkeypatch.setenv("WIKIDATA__ENTITY", "Q42")
    monkeypatch.setenv("WIKIDATA__CACHE_TTL_S", "60")
    cfg = Settings(_env_file=None).wikidata
    assert cfg.user_agent == "MyApp/1.0 (contact: me@example.org)"
    assert cfg.entity == "Q42"
    assert cfg.cache_ttl_s == 60


def test_wikidata_blank_user_agent_is_unset():
    assert WikidataSettings(user_agent="   ").user_agent is None


@pytest.mark.parametrize("entity", ["P31", "Q", "q42", "Q1 } DROP ALL", "wd:Q42"])
def test_wikidata_rejects_bad_entity(entity):
    with pytest.raises(ValidationError):
        WikidataSettings(entity=entity)


@pytest.mark.parametrize("endpoint", ["query.wikidata.org/sparql", "ftp://x/sparql", ""])
def test_wikidata_rejects_bad_endpoint(endpoint):
    with pytest.raises(ValidationError):
        WikidataSettings(endpoint=endpoint)
