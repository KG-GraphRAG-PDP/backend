from __future__ import annotations

from urllib.parse import parse_qs

import httpx
import pytest
import respx

from app.pipeline.models import SourceTask
from app.sources.graphdb import GraphDBSource
from app.sources.graphdb.connection import load_ontology_query
from app.sources.graphdb.prompts import (
    FEW_SHOT_EXAMPLES,
    LAW_IRI,
    PREFIXES,
    add_missing_prefixes,
)
from app.sparql.guard import ensure_select_with_limit
from app.sparql.results import Term
from tests.conftest import ENDPOINT
from tests.fakes import ScriptedChatModel

SCHEMA_TTL = """
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix uu: <https://example.org/uu/ontology#> .
uu:Kewajiban rdfs:subClassOf uu:Norma ; rdfs:label "Kewajiban"@id .
"""
VALID = """SELECT ?norma ?label ?ketentuan ?teks WHERE {
  ?norma a uu:Kewajiban ; rdfs:label ?label ; uu:expressed_in ?ketentuan .
  ?ketentuan uu:teks ?teks .
}"""
ROWS_JSON = {
    "head": {"vars": ["norma", "label", "ketentuan", "teks"]},
    "results": {
        "bindings": [
            {
                "norma": {"type": "uri", "value": f"{LAW_IRI}/norma/pasal/51/ayat/1/kewajiban"},
                "label": {
                    "type": "literal",
                    "value": "Kewajiban — Pasal 51 ayat (1)",
                    "xml:lang": "id",
                },
                "ketentuan": {"type": "uri", "value": f"{LAW_IRI}/pasal/51/ayat/1"},
                "teks": {
                    "type": "literal",
                    "value": "Prosesor Data Pribadi wajib melakukan pemrosesan ...",
                    "xml:lang": "id",
                },
            }
        ]
    },
}
TASK = SourceTask(source="graphdb", sub_question="Apa saja kewajiban Prosesor Data Pribadi?")


def query_of(request: httpx.Request) -> str:
    return parse_qs(request.content.decode())["query"][0]


def make_source(graphdb, llm, **kwargs) -> GraphDBSource:
    source = GraphDBSource(graphdb, llm, schema_query=load_ontology_query(), **kwargs)
    source.schema = SCHEMA_TTL  # skip the schema CONSTRUCT unless a test needs it
    return source


@respx.mock
async def test_happy_path(graphdb):
    llm = ScriptedChatModel(responses=[f"```sparql\n{VALID}\n```"])
    route = respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm).retrieve(TASK)

    assert result.error is None
    assert result.fix_attempts == 0
    assert len(result.items) == 1 and len(result.rows) == 1
    sent = query_of(route.calls.last.request)
    assert sent.startswith("PREFIX ")  # missing prefixes were added
    assert sent.rstrip().endswith("LIMIT 100")  # default row limit appended
    assert result.sparql == sent
    prompt = llm.prompt_text()
    assert TASK.sub_question in prompt
    assert "uu:Kewajiban rdfs:subClassOf uu:Norma" in prompt  # schema injected


@respx.mock
async def test_invalid_sparql_triggers_fix_loop(graphdb):
    llm = ScriptedChatModel(responses=["SELECT ?x WHERE { ?x a uu:Hak ", VALID])
    respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm).retrieve(TASK)

    assert result.error is None
    assert result.fix_attempts == 1
    assert len(llm.calls) == 2
    fix_prompt = llm.prompt_text(1)
    assert "SPARQL syntax error" in fix_prompt  # latest error passed to the fix prompt
    assert "SELECT ?x WHERE { ?x a uu:Hak" in fix_prompt  # failed query passed back


@respx.mock
async def test_graphdb_400_triggers_fix_loop(graphdb):
    llm = ScriptedChatModel(responses=[VALID, VALID.replace("?teks", "?text")])
    respx.post(ENDPOINT).mock(
        side_effect=[
            httpx.Response(400, text="MALFORMED QUERY: unknown function"),
            httpx.Response(200, json=ROWS_JSON),
        ]
    )
    result = await make_source(graphdb, llm).retrieve(TASK)

    assert result.error is None
    assert result.fix_attempts == 1
    assert "MALFORMED QUERY: unknown function" in llm.prompt_text(1)


@respx.mock
async def test_update_from_llm_is_never_sent(graphdb):
    llm = ScriptedChatModel(responses=["DELETE WHERE { ?s ?p ?o }", VALID])
    route = respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm).retrieve(TASK)

    assert result.fix_attempts == 1
    assert route.call_count == 1
    assert "DELETE" not in query_of(route.calls.last.request)
    assert "Update is not allowed" in llm.prompt_text(1)


@respx.mock
async def test_fix_retries_exhausted_returns_error(graphdb):
    llm = ScriptedChatModel(responses=["not sparql"] * 3)
    route = respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm, max_fix_retries=2).retrieve(TASK)

    assert result.error is not None and "syntax error" in result.error
    assert result.fix_attempts == 0 and result.items == []
    assert len(llm.calls) == 3  # 1 generation + 2 fixes
    assert route.call_count == 0
    assert result.sparql == "not sparql"  # last attempt kept for debugging


@respx.mock
async def test_llm_failure_returns_error(graphdb):
    llm = ScriptedChatModel(responses=[RuntimeError("quota exceeded")])
    result = await make_source(graphdb, llm).retrieve(TASK)
    assert "quota exceeded" in result.error
    assert result.items == []


@respx.mock
async def test_graphdb_down_returns_error_without_fix(graphdb):
    llm = ScriptedChatModel(responses=[VALID])
    respx.post(ENDPOINT).mock(side_effect=httpx.ConnectError("refused"))
    result = await make_source(graphdb, llm).retrieve(TASK)
    assert "unreachable" in result.error
    assert len(llm.calls) == 1  # transport errors are not "fixable" by the LLM


@respx.mock
async def test_schema_is_loaded_lazily_and_compacted(graphdb):
    llm = ScriptedChatModel(responses=[VALID])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["accept"] == "text/turtle":
            return httpx.Response(200, text=SCHEMA_TTL)
        return httpx.Response(200, json=ROWS_JSON)

    route = respx.post(ENDPOINT).mock(side_effect=handler)
    source = GraphDBSource(graphdb, llm, schema_query=load_ontology_query())
    result = await source.retrieve(TASK)
    assert result.error is None
    assert source.schema is not None and "@prefix uu:" in source.schema
    assert route.call_count == 2  # schema CONSTRUCT + SELECT

    llm.responses.append(VALID)
    await source.retrieve(TASK)
    assert route.call_count == 3  # schema is cached: only the SELECT this time


def test_row_to_item_prefers_ketentuan_iri(graphdb):
    source = make_source(graphdb, ScriptedChatModel())
    row = {
        "norma": Term(f"{LAW_IRI}/norma/pasal/51/ayat/1/kewajiban", "uri"),
        "label": Term("Kewajiban — Pasal 51 ayat (1)", "literal", lang="id"),
        "ketentuan": Term(f"{LAW_IRI}/pasal/51/ayat/1", "uri"),
        "teks": Term("x" * 2500, "literal", lang="id"),
    }
    item = source.row_to_item(row)
    assert item.uri == f"{LAW_IRI}/pasal/51/ayat/1"
    assert item.label == "Kewajiban — Pasal 51 ayat (1)"
    assert item.text.startswith(f"norma: {LAW_IRI}/norma/")
    assert " | label: Kewajiban" in item.text
    assert "x" * 2000 + "…" in item.text and "x" * 2001 not in item.text
    assert item.data["teks"] == "x" * 2500


def test_row_to_item_fallbacks(graphdb):
    source = make_source(graphdb, ScriptedChatModel())
    only_other_iri = source.row_to_item({"x": Term("https://example.org/other", "uri")})
    assert only_other_iri.uri == "https://example.org/other"
    assert only_other_iri.label is None
    no_iri = source.row_to_item({"n": Term("42", "literal")})
    assert no_iri.uri == LAW_IRI


def test_add_missing_prefixes():
    query = "SELECT ?n WHERE { ?n a uu:Hak ; rdfs:label ?l }"
    out = add_missing_prefixes(query)
    assert "PREFIX uu: <https://example.org/uu/ontology#>" in out
    assert "PREFIX rdfs:" in out
    assert "PREFIX skos:" not in out
    declared = "PREFIX uu: <https://example.org/uu/ontology#>\n" + query
    assert add_missing_prefixes(declared).count("PREFIX uu:") == 1
    iri_only = "SELECT * WHERE { ?s <http://www.w3.org/2000/01/rdf-schema#label> ?o }"
    assert add_missing_prefixes(iri_only) == iri_only


@pytest.mark.parametrize(("question", "query"), FEW_SHOT_EXAMPLES)
def test_few_shot_examples_pass_the_guard(question, query):
    assert ensure_select_with_limit(add_missing_prefixes(query), limit=100)
    assert ensure_select_with_limit(f"{PREFIXES}\n{query}", limit=100)


@respx.mock
async def test_slow_model_reports_llm_timeout_not_generic(graphdb):
    llm = ScriptedChatModel(responses=[VALID], delay_s=1.0)
    route = respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm, time_budget_s=0.1).retrieve(TASK)
    assert "SPARQL generation" in result.error
    assert "did not respond within" in result.error
    assert route.call_count == 0


@respx.mock
async def test_budget_shared_by_fix_attempts(graphdb):
    # each call takes 0.15 s; a 0.4 s budget allows the generation and at most 2 fixes
    llm = ScriptedChatModel(responses=["bad"] * 10, delay_s=0.15)
    respx.post(ENDPOINT).respond(json=ROWS_JSON)
    result = await make_source(graphdb, llm, time_budget_s=0.4, max_fix_retries=10).retrieve(TASK)
    assert result.error is not None
    assert "SPARQL fix" in result.error
    assert len(llm.calls) <= 3


@respx.mock
async def test_graphdb_evaluation_error_triggers_fix_loop(graphdb):
    llm = ScriptedChatModel(responses=[VALID, VALID])
    respx.post(ENDPOINT).mock(
        side_effect=[
            httpx.Response(500, text="Query evaluation error: Unknown function 'uu:nope'"),
            httpx.Response(200, json=ROWS_JSON),
        ]
    )
    result = await make_source(graphdb, llm).retrieve(TASK)
    assert result.error is None
    assert result.fix_attempts == 1
    assert "Query evaluation error: Unknown function" in llm.prompt_text(1)


@respx.mock
async def test_graphdb_query_timeout_is_not_sent_to_the_llm(graphdb):
    llm = ScriptedChatModel(responses=[VALID])
    respx.post(ENDPOINT).respond(503, text="Query interrupted: Query evaluation took too long")
    result = await make_source(graphdb, llm).retrieve(TASK)
    assert "took too long" in result.error
    assert len(llm.calls) == 1  # a timeout is not a query bug: no fix attempt
