"""GraphDB knowledge source: Gemini text-to-SPARQL over the UU PDP graph."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Mapping

from rdflib import Graph

from app.core.errors import InvalidSparqlError, LLMError, SparqlError, SparqlQueryRejectedError
from app.llm.gemini import ChatModel, ainvoke_text
from app.pipeline.models import ContextItem, SourceResult, SourceTask
from app.sources.graphdb.prompts import (
    FEW_SHOT_TEXT,
    LAW_IRI,
    MODELLING_NOTES,
    OUTPUT_RULES,
    PREFIX_MAP,
    PREFIXES,
    SPARQL_FIX_TEMPLATE,
    SPARQL_GENERATION_TEMPLATE,
    add_missing_prefixes,
)
from app.sparql.client import AsyncSparqlClient
from app.sparql.guard import ensure_select_with_limit, strip_code_fences
from app.sparql.results import Term, rows_to_strings

logger = logging.getLogger(__name__)

# Priority order for picking a row's citation IRI and label (§5.5).
URI_VARS = ("ketentuan", "bagian", "norma", "konsep", "sumber", "sanksi")
LABEL_VARS = ("label", "istilah", "larangan", "sanksi")
MAX_CELL_CHARS = 2_000
_PROVISION_IRI = re.compile(
    rf"{re.escape(LAW_IRI)}/pasal/[0-9]+(?:/(?:ayat|huruf|angka)/[0-9a-z]+)*"
)

DESCRIPTION = (
    "The full text and structure of UU 27/2022: chapters, articles (Pasal), paragraphs (ayat), "
    "letters (huruf), official elucidation (Penjelasan), defined terms, personal-data "
    "categories, actors (Subjek, Pengendali, Prosesor Data Pribadi, lembaga), and norms (hak, "
    "kewajiban, larangan, kebolehan, kewenangan) with their sanctions and exceptions."
)


class GraphDBSource:
    name = "graphdb"
    ref_prefix = "G"
    display_name = "UU PDP knowledge graph (GraphDB)"
    description = DESCRIPTION

    def __init__(
        self,
        client: AsyncSparqlClient,
        llm: ChatModel,
        *,
        schema_query: str,
        max_rows: int = 100,
        max_fix_retries: int = 3,
        time_budget_s: float = 43.0,
    ) -> None:
        self.client = client
        self.llm = llm
        self.schema_query = schema_query
        self.max_rows = max_rows
        self.max_fix_retries = max_fix_retries
        # Total time for generation + fixes. Keep it below the retriever's per-source timeout
        # so a slow model is reported as such rather than as a generic retriever timeout.
        self.time_budget_s = time_budget_s
        self.schema: str | None = None
        self._schema_lock = asyncio.Lock()

    # -- lifecycle ---------------------------------------------------------------------------

    async def startup(self) -> None:
        if not await self.client.ask():
            raise SparqlError(f"GraphDB repository {self.client.display_endpoint} is empty")
        await self._ensure_schema()

    async def health(self) -> bool:
        try:
            return await self.client.ask()
        except SparqlError:
            return False

    async def _ensure_schema(self) -> str:
        """Load the ontology schema once (lazily, if startup could not reach GraphDB)."""
        if self.schema is not None:
            return self.schema
        async with self._schema_lock:
            if self.schema is None:
                turtle = await self.client.construct_turtle(self.schema_query)
                self.schema = await asyncio.to_thread(_compact_turtle, turtle)
                logger.info("GraphDB schema loaded: %d characters", len(self.schema))
        return self.schema

    # -- retrieval ---------------------------------------------------------------------------

    async def retrieve(self, task: SourceTask) -> SourceResult:
        started = time.perf_counter()
        result = SourceResult(source=self.name)
        try:
            schema = await self._ensure_schema()
            query, rows, attempts = await self._generate_and_run(task.sub_question, schema, result)
        except (LLMError, SparqlError) as exc:
            result.error = str(exc)
            logger.warning("graphdb retrieval failed: %s", exc)
        else:
            rows = rows[: self.max_rows]
            result.sparql = query
            result.fix_attempts = attempts
            await self._complete_provision_lists(rows, result, started)
            result.rows = rows_to_strings(rows)
            result.items = [self.row_to_item(row) for row in rows]
        result.elapsed_ms = round((time.perf_counter() - started) * 1000)
        logger.info(
            "graphdb: %d rows, %d fix attempt(s), %d ms",
            len(result.rows),
            result.fix_attempts,
            result.elapsed_ms,
        )
        return result

    async def _complete_provision_lists(
        self, rows: list[dict[str, Term]], result: SourceResult, started: float
    ) -> None:
        """Read the lettered or numbered items following a retrieved statutory lead-in."""
        remaining_rows = self.max_rows - len(rows)
        if remaining_rows <= 0:
            return

        provisions: set[str] = set()
        lead_ins: set[str] = set()
        for row in rows:
            provision, text = row.get("ketentuan"), row.get("teks")
            if not (
                provision
                and provision.type == "uri"
                and _PROVISION_IRI.fullmatch(provision.value)
                and text
                and text.type == "literal"
                and text.value.strip()
            ):
                continue
            provisions.add(provision.value)
            if text.value.rstrip().endswith(":"):
                lead_ins.add(provision.value)
        if not lead_ins:
            return

        # The IRI pattern above restricts both VALUES lists to local statutory subdivisions.
        parents = " ".join(f"<{uri}>" for uri in sorted(lead_ins))
        existing = " ".join(f"<{uri}>" for uri in sorted(provisions))
        query = add_missing_prefixes(
            f"""\
SELECT DISTINCT ?induk ?ketentuan ?label ?teks ?urutan WHERE {{
  VALUES ?induk {{ {parents} }}
  ?induk uu:has_part ?ketentuan .
  ?ketentuan a ?jenis ; uu:teks ?teks .
  VALUES ?jenis {{ uu:Huruf uu:Angka }}
  MINUS {{ VALUES ?ketentuan {{ {existing} }} }}
  OPTIONAL {{ ?ketentuan rdfs:label ?label }}
  OPTIONAL {{ ?ketentuan uu:urutan ?urutan }}
}}
ORDER BY ?induk ?urutan ?ketentuan
LIMIT {remaining_rows}"""
        )
        result.supporting_sparql = query
        remaining_time = self.time_budget_s - (time.perf_counter() - started)
        try:
            async with asyncio.timeout(min(2.0, remaining_time)):
                children = await self.client.select(query)
        except (TimeoutError, SparqlError) as exc:
            logger.warning("graphdb list retrieval failed: %s", exc or type(exc).__name__)
            result.warning = "Rincian huruf atau angka tidak berhasil diambil dari GraphDB."
        else:
            rows.extend(children[:remaining_rows])

    async def _generate_and_run(
        self, question: str, schema: str, result: SourceResult
    ) -> tuple[str, list[dict[str, Term]], int]:
        common = {
            "prefixes": PREFIXES,
            "schema": schema,
            "notes": MODELLING_NOTES,
            "rules": OUTPUT_RULES,
            "examples": FEW_SHOT_TEXT,
            "prompt": question,
        }
        deadline = time.monotonic() + self.time_budget_s
        min_call_s = min(1.0, self.time_budget_s / 10)  # don't start a call that cannot finish

        async def call_llm(messages: list, purpose: str) -> str:
            remaining = deadline - time.monotonic()
            if remaining < min_call_s:
                raise LLMError(
                    f"{purpose}: time budget of {self.time_budget_s:.0f}s used up "
                    f"after {attempt} fix attempt(s)"
                )
            return await ainvoke_text(self.llm, messages, purpose=purpose, timeout_s=remaining)

        attempt = 0
        messages = SPARQL_GENERATION_TEMPLATE.format_messages(**common)
        reply = await call_llm(messages, "SPARQL generation")
        while True:
            candidate = add_missing_prefixes(strip_code_fences(reply))
            result.sparql = candidate  # keep the latest attempt visible if everything fails
            logger.info("graphdb SPARQL (attempt %d):\n%s", attempt, candidate)
            try:
                query = ensure_select_with_limit(candidate, limit=self.max_rows)
                result.sparql = query
                return query, await self.client.select(query), attempt
            except (InvalidSparqlError, SparqlQueryRejectedError) as exc:
                if attempt >= self.max_fix_retries:
                    raise
                attempt += 1
                logger.info("graphdb SPARQL rejected (%s); fix attempt %d", exc, attempt)
                messages = SPARQL_FIX_TEMPLATE.format_messages(
                    **common, generated_sparql=candidate, error_message=str(exc)
                )
                reply = await call_llm(messages, "SPARQL fix")

    # -- mapping -----------------------------------------------------------------------------

    def row_to_item(self, row: Mapping[str, Term]) -> ContextItem:
        uri = next(
            (row[v].value for v in URI_VARS if v in row and row[v].type == "uri"),
            next((t.value for t in row.values() if t.type == "uri"), LAW_IRI),
        )
        label = next(
            (row[v].value for v in LABEL_VARS if v in row and row[v].type == "literal"), None
        )
        text = " | ".join(f"{var}: {_cell(term.value)}" for var, term in row.items())
        return ContextItem(
            source=self.name,
            uri=uri,
            label=label,
            text=text,
            data={var: term.value for var, term in row.items()},
        )


def _cell(value: str) -> str:
    return value if len(value) <= MAX_CELL_CHARS else value[:MAX_CELL_CHARS] + "…"


def _compact_turtle(turtle: str) -> str:
    """Re-serialise the schema with short prefixes to save prompt tokens."""
    graph = Graph()
    graph.parse(data=turtle, format="turtle")
    for prefix, iri in PREFIX_MAP.items():
        graph.bind(prefix, iri, override=True, replace=True)
    return graph.serialize(format="turtle")
