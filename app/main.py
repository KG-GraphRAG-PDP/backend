"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.language_models import BaseChatModel

from app.api.error_handlers import register_error_handlers
from app.api.middleware import RequestIdMiddleware
from app.api.routers import entities, health, query, sparql
from app.core.config import LLMRole, Settings, get_settings
from app.core.errors import LLMError
from app.core.logging import configure_logging
from app.llm.gemini import build_chat_model
from app.pipeline.orchestrator import GraphRAGPipeline
from app.pipeline.planner import LLMPlanner
from app.pipeline.retriever import Retriever
from app.pipeline.synthesizer import Synthesizer
from app.sources.base import SourceRegistry
from app.sources.graphdb import GraphDBSource
from app.sources.graphdb.connection import (
    build_graphdb_client,
    check_graphdb,
    linked_wikidata_entity,
    load_ontology_query,
    log_status,
)
from app.sources.graphdb.explorer import GraphDBExplorer
from app.sources.wikidata import WikidataSource, build_wikidata_client
from app.sparql.client import AsyncSparqlClient

logger = logging.getLogger(__name__)

LLMFactory = Callable[[LLMRole], BaseChatModel]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    llm_factory: LLMFactory = app.state.llm_factory
    startup_errors: list[str] = []
    app.state.startup_errors = startup_errors
    app.state.pipeline = None
    app.state.wikidata_source = None

    http = httpx.AsyncClient()
    # Separate client for Wikidata (§5.11): its own User-Agent, no GraphDB credentials.
    wikidata_http = httpx.AsyncClient()
    try:
        client = build_graphdb_client(settings, http)
        app.state.graphdb_client = client
        app.state.explorer = GraphDBExplorer(client)  # fixed queries only: no LLM needed
        app.state.ontology_query = load_ontology_query()
        # check_graphdb never raises for endpoint problems: the app starts even if GraphDB is down.
        status = await check_graphdb(client, app.state.ontology_query)
        app.state.graphdb_status = status
        log_status(status, logger)

        registry = SourceRegistry()
        app.state.registry = registry
        await _setup_wikidata(app, settings, registry, wikidata_http, startup_errors, client)
        try:
            planner_llm = llm_factory("planner")
            sparql_llm = llm_factory("sparql")
            synthesizer_llm = llm_factory("synthesizer")
        except LLMError as exc:
            startup_errors.append(f"gemini: {exc}")
            logger.warning("query pipeline disabled: %s", exc)
        else:
            graphdb_source = GraphDBSource(
                client,
                sparql_llm,
                schema_query=app.state.ontology_query,
                max_rows=settings.graphdb.max_result_rows,
                max_fix_retries=settings.pipeline.max_fix_retries,
                # Leave headroom for the GraphDB query itself inside the retriever timeout.
                time_budget_s=max(1.0, settings.pipeline.source_timeout_s - 2),
            )
            registry.register(graphdb_source)
            try:
                await graphdb_source.startup()
            except Exception as exc:  # noqa: BLE001 - stay up; the schema loads lazily later
                startup_errors.append(f"graphdb: {exc}")
                logger.warning("graphdb source startup failed: %s", exc)
            app.state.pipeline = GraphRAGPipeline(
                # Built after every source is registered: the prompt lists their descriptions.
                planner=LLMPlanner(
                    planner_llm,
                    sources=registry.descriptions(),
                    timeout_s=settings.gemini.timeout_s,
                ),
                retriever=Retriever(registry, timeout_s=settings.pipeline.source_timeout_s),
                synthesizer=Synthesizer(synthesizer_llm, timeout_s=settings.gemini.timeout_s),
                registry=registry,
            )
        yield
    finally:
        await http.aclose()
        await wikidata_http.aclose()


async def _setup_wikidata(
    app: FastAPI,
    settings: Settings,
    registry: SourceRegistry,
    http: httpx.AsyncClient,
    startup_errors: list[str],
    graphdb_client: AsyncSparqlClient,
) -> None:
    """Register the Wikidata source. It needs no LLM; a failed first fetch is only logged.

    The item id comes from the law's skos:exactMatch link in GraphDB when there is one,
    otherwise from WIKIDATA__ENTITY.
    """
    try:
        client = build_wikidata_client(settings, http)
    except ValueError as exc:
        startup_errors.append(f"wikidata: disabled, {exc}")
        logger.warning("wikidata source disabled: %s", exc)
        return
    cfg = settings.wikidata
    entity = await linked_wikidata_entity(graphdb_client)
    if entity is None:
        entity = cfg.entity
        logger.info("wikidata: using WIKIDATA__ENTITY=%s", entity)
    elif entity != cfg.entity:
        logger.warning(
            "wikidata: GraphDB links the law to %s, which differs from WIKIDATA__ENTITY=%s; "
            "using %s",
            entity,
            cfg.entity,
            entity,
        )
    else:
        logger.info("wikidata: using %s (linked from GraphDB)", entity)
    source = WikidataSource(
        client,
        entity=entity,
        cache_ttl_s=cfg.cache_ttl_s,
        retry_after_s=cfg.retry_after_s,
    )
    registry.register(source)
    app.state.wikidata_source = source
    try:
        await source.startup()
    except Exception as exc:  # noqa: BLE001 - stay up; the card is fetched on first use
        startup_errors.append(f"wikidata: {exc}")
        logger.warning("wikidata source startup failed: %s", exc)


def create_app(
    settings: Settings | None = None, *, llm_factory: LLMFactory | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(title="UU PDP GraphRAG API", version="0.2.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.llm_factory = llm_factory or (lambda role: build_chat_model(settings, role))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        # Let browser clients read the diagnostic response headers.
        expose_headers=["X-Request-ID", "X-Query-Form", "X-Elapsed-Ms"],
    )
    app.add_middleware(RequestIdMiddleware)
    register_error_handlers(app)
    app.include_router(health.router)
    app.include_router(query.router)
    app.include_router(entities.router)
    if settings.api.direct_sparql_enabled:  # disabled -> the route does not exist (404)
        app.include_router(sparql.router)
    return app


app = create_app()
