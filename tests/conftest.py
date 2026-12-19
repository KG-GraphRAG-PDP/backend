from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from app.core.config import ApiSettings, GeminiSettings, GraphDBSettings, Settings
from app.sources.graphdb.connection import build_graphdb_client
from app.sparql.client import AsyncSparqlClient

ENDPOINT = "http://graphdb.test:7200/repositories/uu-pdp"


def make_settings(**graphdb: object) -> Settings:
    # _env_file=None so a developer's local .env never leaks into unit tests.
    return Settings(
        _env_file=None,
        graphdb=GraphDBSettings(query_endpoint=ENDPOINT, **graphdb),
        api=ApiSettings(),
        # GEMINI__MODEL has no default; tests must not depend on a developer's .env.
        gemini=GeminiSettings(model="gemini-test-model"),
    )


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
async def http() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as client:
        yield client


@pytest.fixture
def graphdb(settings: Settings, http: httpx.AsyncClient) -> AsyncSparqlClient:
    return build_graphdb_client(settings, http)
