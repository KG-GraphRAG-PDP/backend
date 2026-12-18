"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routers import health
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.sparql.graphdb import (
    build_graphdb_client,
    check_graphdb,
    load_ontology_query,
    log_status,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    http = httpx.AsyncClient()
    try:
        client = build_graphdb_client(settings, http)
        app.state.graphdb_client = client
        app.state.ontology_query = load_ontology_query()
        # check_graphdb never raises for endpoint problems: the app starts even if GraphDB is down.
        status = await check_graphdb(client, app.state.ontology_query)
        app.state.graphdb_status = status
        log_status(status, logger)
        yield
    finally:
        await http.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="UU PDP GraphRAG API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    return app


app = create_app()
