from __future__ import annotations

import pytest

from app.core.errors import InvalidSparqlError
from app.sparql.guard import ensure_select_with_limit, inspect_query, strip_code_fences


@pytest.mark.parametrize(
    ("query", "form"),
    [
        ("SELECT * WHERE { ?s ?p ?o }", "SELECT"),
        ("ASK { ?s ?p ?o }", "ASK"),
        ("CONSTRUCT WHERE { ?s ?p ?o }", "CONSTRUCT"),
        ("DESCRIBE <https://example.org/uu/data/2022/27>", "DESCRIBE"),
        (
            "PREFIX uu: <https://example.org/uu/ontology#>\nSELECT ?n WHERE { ?n a uu:Hak }",
            "SELECT",
        ),
    ],
)
def test_detects_query_form(query, form):
    assert inspect_query(query) == form


@pytest.mark.parametrize(
    "update",
    [
        "INSERT DATA { <urn:a> <urn:b> <urn:c> }",
        "DELETE WHERE { ?s ?p ?o }",
        "DROP ALL",
        "LOAD <http://example.org/data.ttl>",
        "CLEAR DEFAULT",
    ],
)
def test_rejects_updates(update):
    with pytest.raises(InvalidSparqlError, match="Update is not allowed"):
        inspect_query(update)


@pytest.mark.parametrize("bad", ["", "   ", "SELEC * WHERE {", "SELECT * WHERE { ?s x:p ?o }"])
def test_rejects_empty_and_invalid(bad):
    with pytest.raises(InvalidSparqlError):
        inspect_query(bad)


def test_rejects_oversize():
    query = "SELECT * WHERE { ?s ?p ?o }" + " " * 100
    with pytest.raises(InvalidSparqlError, match="too long"):
        inspect_query(query, max_chars=50)


def test_appends_limit_when_missing():
    out = ensure_select_with_limit("SELECT * WHERE { ?s ?p ?o }", limit=100)
    assert out.endswith("LIMIT 100")
    assert inspect_query(out) == "SELECT"


def test_keeps_existing_limit():
    query = "SELECT * WHERE { ?s ?p ?o } ORDER BY ?s LIMIT 5"
    assert ensure_select_with_limit(query, limit=100) == query


def test_offset_only_still_gets_limit():
    out = ensure_select_with_limit("SELECT * WHERE { ?s ?p ?o } OFFSET 10", limit=7)
    assert out.endswith("LIMIT 7")


def test_limit_after_group_by():
    query = "SELECT ?p (COUNT(*) AS ?n) WHERE { ?s ?p ?o } GROUP BY ?p ORDER BY DESC(?n)"
    assert ensure_select_with_limit(query, limit=10).endswith("LIMIT 10")


@pytest.mark.parametrize("query", ["ASK { ?s ?p ?o }", "CONSTRUCT WHERE { ?s ?p ?o }"])
def test_ensure_select_rejects_other_forms(query):
    with pytest.raises(InvalidSparqlError, match="only SELECT"):
        ensure_select_with_limit(query, limit=10)


def test_ensure_select_rejects_update():
    with pytest.raises(InvalidSparqlError, match="Update"):
        ensure_select_with_limit("DELETE WHERE { ?s ?p ?o }", limit=10)


@pytest.mark.parametrize(
    "text",
    [
        "```sparql\nSELECT * WHERE { ?s ?p ?o }\n```",
        "```SPARQL\nSELECT * WHERE { ?s ?p ?o }\n```",
        "```\nSELECT * WHERE { ?s ?p ?o }\n```",
        "Here is the query:\n```sparql\nSELECT * WHERE { ?s ?p ?o }\n```\nHope it helps.",
        "  SELECT * WHERE { ?s ?p ?o }  ",
    ],
)
def test_strip_code_fences(text):
    assert strip_code_fences(text) == "SELECT * WHERE { ?s ?p ?o }"


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * WHERE { SERVICE <http://example.org/sparql> { ?s ?p ?o } }",
        "SELECT * WHERE { ?a ?b ?c OPTIONAL { SERVICE SILENT <http://x/> { ?s ?p ?o } } }",
        "SELECT * WHERE { { ?a ?b ?c } UNION { SERVICE <http://x/> { ?s ?p ?o } } }",
        "ASK { FILTER EXISTS { SERVICE <http://x/> { ?s ?p ?o } } }",
        "CONSTRUCT { ?s ?p ?o } WHERE { SERVICE <http://x/> { ?s ?p ?o } }",
    ],
)
def test_rejects_service_anywhere(query):
    with pytest.raises(InvalidSparqlError, match="SERVICE"):
        inspect_query(query)


def test_service_rejected_for_llm_queries_too():
    with pytest.raises(InvalidSparqlError, match="SERVICE"):
        ensure_select_with_limit("SELECT * WHERE { SERVICE <http://x/> { ?s ?p ?o } }", limit=5)


def test_service_as_plain_iri_text_is_fine():
    assert inspect_query('SELECT * WHERE { ?s ?p "SERVICE <http://x/>" }') == "SELECT"
