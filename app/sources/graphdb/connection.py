"""GraphDB connection: client construction and the connection/content self-check.

Used by GraphDBSource, GET /health, GET /health/graphdb and scripts/check_graphdb.py.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
from rdflib import Graph

from app.core.config import WIKIDATA_ENTITY_RE, Settings
from app.core.errors import SparqlError
from app.sparql.client import AsyncSparqlClient

logger = logging.getLogger(__name__)

ONTOLOGY_QUERY_PATH = Path(__file__).resolve().parent / "queries" / "ontology.rq"

# How GraphDB marks 5xx responses that are not server failures (checked against GraphDB):
#   500 "Query evaluation error: Unknown function ..."   -> the query is at fault
#   503 "Query interrupted: Query evaluation took too long" -> GraphDB's query timeout
GRAPHDB_QUERY_ERROR_PREFIXES = ("Query evaluation error",)
GRAPHDB_TIMEOUT_PREFIXES = ("Query interrupted",)

UU_PDP_IRI = "https://example.org/uu/data/2022/27"
UU_CLASS_IRI = "https://example.org/uu/ontology#UndangUndang"

ASK_NONEMPTY = "ASK { ?s ?p ?o }"
COUNT_TRIPLES = "SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }"
ASK_UU_PDP = f"ASK {{ <{UU_PDP_IRI}> a <{UU_CLASS_IRI}> }}"


WD_ENTITY_PREFIX = "http://www.wikidata.org/entity/"
# The law node links to its Wikidata item (KG update, EXPLORER_AND_KG_UPDATE.md §B3.3).
LINKED_WIKIDATA_QUERY = f"""\
PREFIX skos: <http://www.w3.org/2004/02/skos/core#>
SELECT ?wd WHERE {{
  <{UU_PDP_IRI}> skos:exactMatch ?wd .
  FILTER(STRSTARTS(STR(?wd), "{WD_ENTITY_PREFIX}Q"))
}}
LIMIT 1"""


async def linked_wikidata_entity(client: AsyncSparqlClient) -> str | None:
    """The law's Wikidata item id (e.g. ``Q129566676``) from GraphDB, or None when there is
    no valid link or GraphDB cannot be asked."""
    try:
        rows = await client.select(LINKED_WIKIDATA_QUERY)
    except SparqlError as exc:
        logger.warning("could not read the law's Wikidata link from GraphDB: %s", exc)
        return None
    for row in rows:
        term = row.get("wd")
        if term is None or term.type != "uri" or not term.value.startswith(WD_ENTITY_PREFIX):
            continue
        qid = term.value[len(WD_ENTITY_PREFIX) :]
        if WIKIDATA_ENTITY_RE.fullmatch(qid):
            return qid
        logger.warning("ignoring malformed Wikidata link in GraphDB: %s", term.value[:200])
    return None


def load_ontology_query(path: Path = ONTOLOGY_QUERY_PATH) -> str:
    return path.read_text(encoding="utf-8")


def build_graphdb_client(settings: Settings, http: httpx.AsyncClient) -> AsyncSparqlClient:
    cfg = settings.graphdb
    auth = None
    if cfg.username:
        password = cfg.password.get_secret_value() if cfg.password else ""
        auth = (cfg.username, password)
    return AsyncSparqlClient(
        cfg.query_endpoint,
        http=http,
        auth=auth,
        timeout_s=cfg.query_timeout_s + 5,
        extra_params={"infer": "true", "timeout": str(cfg.query_timeout_s)},
        query_error_prefixes=GRAPHDB_QUERY_ERROR_PREFIXES,
        timeout_prefixes=GRAPHDB_TIMEOUT_PREFIXES,
    )


@dataclass
class CheckResult:
    name: str
    description: str
    ok: bool = False
    value: Any = None
    elapsed_ms: int = 0
    error: str | None = None


@dataclass
class GraphDBStatus:
    endpoint: str
    checks: list[CheckResult] = field(default_factory=list)
    elapsed_ms: int = 0

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.ok for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, **asdict(self)}


async def _run_check(
    name: str,
    description: str,
    probe: Callable[[], Awaitable[tuple[bool, Any, str | None]]],
) -> CheckResult:
    """Run one probe; any exception is recorded on the result instead of propagating."""
    result = CheckResult(name=name, description=description)
    started = time.perf_counter()
    try:
        result.ok, result.value, result.error = await probe()
    except Exception as exc:  # noqa: BLE001 - one failing check must not stop the others
        result.ok = False
        result.error = f"{type(exc).__name__}: {exc}"
    result.elapsed_ms = round((time.perf_counter() - started) * 1000)
    return result


async def check_reachable(client: AsyncSparqlClient) -> CheckResult:
    """Check (a): the repository answers and contains at least one triple."""

    async def probe() -> tuple[bool, Any, str | None]:
        nonempty = await client.ask(ASK_NONEMPTY)
        return nonempty, nonempty, None if nonempty else "repository is empty"

    return await _run_check("reachable", ASK_NONEMPTY, probe)


async def check_graphdb(client: AsyncSparqlClient, ontology_query: str) -> GraphDBStatus:
    """Run all four checks concurrently. Never raises for endpoint problems."""

    async def count_triples() -> tuple[bool, Any, str | None]:
        rows = await client.select(COUNT_TRIPLES)
        if not rows or "n" not in rows[0]:
            return False, None, "COUNT query returned no binding for ?n"
        count = int(rows[0]["n"].value)
        return count > 0, count, None if count > 0 else "repository has 0 triples"

    async def uu_pdp_loaded() -> tuple[bool, Any, str | None]:
        loaded = await client.ask(ASK_UU_PDP)
        return loaded, loaded, None if loaded else f"<{UU_PDP_IRI}> a uu:UndangUndang not found"

    async def ontology_schema() -> tuple[bool, Any, str | None]:
        turtle = await client.construct_turtle(ontology_query)
        graph = await asyncio.to_thread(Graph().parse, data=turtle, format="turtle")
        size = len(graph)
        return size > 0, size, None if size > 0 else "ontology CONSTRUCT returned no triples"

    started = time.perf_counter()
    checks = await asyncio.gather(
        check_reachable(client),
        _run_check("triple_count", COUNT_TRIPLES, count_triples),
        _run_check("uu_pdp_loaded", ASK_UU_PDP, uu_pdp_loaded),
        _run_check(
            "ontology_schema", "CONSTRUCT app/sources/graphdb/queries/ontology.rq", ontology_schema
        ),
    )
    status = GraphDBStatus(
        endpoint=client.display_endpoint,
        checks=list(checks),
        elapsed_ms=round((time.perf_counter() - started) * 1000),
    )
    return status


def log_status(status: GraphDBStatus, log: logging.Logger = logger) -> None:
    level = logging.INFO if status.ok else logging.WARNING
    log.log(level, "GraphDB %s: %s", status.endpoint, "OK" if status.ok else "DEGRADED")
    for check in status.checks:
        if check.ok:
            log.log(level, "  [PASS] %s = %s (%d ms)", check.name, check.value, check.elapsed_ms)
        else:
            log.log(level, "  [FAIL] %s (%d ms): %s", check.name, check.elapsed_ms, check.error)
