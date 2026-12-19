"""Explorer query building: escaping, identifier validation, guard (EXPLORER_AND_KG_UPDATE §A5)."""

from __future__ import annotations

import pytest
from rdflib import Literal
from rdflib.plugins.sparql import prepareQuery

from app.core.errors import InvalidEntityIdentifierError
from app.sources.graphdb.explorer_queries import (
    ExplorerQueries,
    clean_search,
    compact_iri,
    resolve_identifier,
)
from app.sparql.guard import inspect_query

QUERIES = ExplorerQueries()
P46 = "https://example.org/uu/data/2022/27/pasal/46/ayat/1"


def literals_in(query: str) -> list[str]:
    """Every string literal in the parsed query (rdflib algebra), excluding the template's own."""
    found: list[str] = []

    def walk(node, seen):
        if id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, Literal):
            found.append(str(node))
        elif isinstance(node, dict):
            for value in node.values():
                walk(value, seen)
        elif isinstance(node, list | tuple | set):
            for value in node:
                walk(value, seen)

    walk(prepareQuery(query).algebra, set())
    template_literals = {"https://example.org/uu/", " "}
    return [text for text in found if text not in template_literals]


@pytest.mark.parametrize(
    "q",
    [
        'x") } ; DROP ALL #',
        'say "hello"',
        "braces { } and # hash",
        "back\\slash",
        "DROP ALL",
        "it's ) ; DELETE WHERE { ?s ?p ?o }",
        "pengendali",
    ],
)
@pytest.mark.parametrize("build", ["list", "count"])
def test_search_text_stays_a_plain_literal(q, build):
    query = QUERIES.list(q, None, 50, 0) if build == "list" else QUERIES.count(q, None)
    assert inspect_query(query, max_chars=20_000) == "SELECT"
    assert literals_in(query) == [q]  # exactly the user's text, as one string literal


def test_control_characters_are_stripped():
    assert clean_search("a\x00b\nc\x1f\x7fd\te") == "abcde"
    query = QUERIES.list("line\nbreak", None, 50, 0)
    assert literals_in(query) == ["linebreak"]


@pytest.mark.parametrize("q", [None, "", "   ", "\n\t\x00"])
def test_empty_search_means_no_filter(q):
    assert clean_search(q) is None
    assert "CONTAINS" not in QUERIES.list(q, None, 50, 0)


def test_search_is_capped_at_100_characters():
    assert clean_search("x" * 150) == "x" * 100


def test_no_filters_leave_no_placeholders():
    for query in (QUERIES.list(None, None, 50, 0), QUERIES.count(None, None)):
        assert "#TYPE_FILTER#" not in query and "#LABEL_FILTER#" not in query
        assert "#LIMIT#" not in query and "#OFFSET#" not in query


def test_type_filter_and_paging():
    query = QUERIES.list(None, "https://example.org/uu/ontology#Pasal", 20, 40)
    assert "?entity a <https://example.org/uu/ontology#Pasal> ." in query
    assert query.rstrip().endswith("LIMIT 20 OFFSET 40")


@pytest.mark.parametrize(("limit", "offset"), [(0, 0), (201, 0), (10, -1), (True, 0)])
def test_paging_values_are_range_checked(limit, offset):
    with pytest.raises(ValueError):
        QUERIES.list(None, None, limit, offset)


def test_entity_queries_use_the_iri():
    assert f"<{P46}> ?p ?o ." in QUERIES.outgoing(P46)
    incoming = QUERIES.incoming(P46)
    assert f"?s ?p <{P46}> ." in incoming
    assert incoming.rstrip().endswith("LIMIT 501")


# -- identifiers --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "iri"),
    [
        (P46, P46),
        ("http://www.wikidata.org/entity/Q129566676", "http://www.wikidata.org/entity/Q129566676"),
        ("https://example.org/uu/ontology#Pasal", "https://example.org/uu/ontology#Pasal"),
        ("uu:Pasal", "https://example.org/uu/ontology#Pasal"),
        ("uu:Kewajiban", "https://example.org/uu/ontology#Kewajiban"),
        ("skos:Concept", "http://www.w3.org/2004/02/skos/core#Concept"),
        ("doc:pasal/46/ayat/1", P46),
        ("rdfs:label", "http://www.w3.org/2000/01/rdf-schema#label"),
        ("  uu:Pasal  ", "https://example.org/uu/ontology#Pasal"),
        ("https://example.org/x\n", "https://example.org/x"),  # surrounding blanks stripped
    ],
)
def test_valid_identifiers(value, iri):
    assert resolve_identifier(value) == iri


@pytest.mark.parametrize(
    "value",
    [
        "",
        "Pasal",  # bare word
        "javascript:x",  # unknown prefix
        "foo:bar",
        "ftp://example.org/x",
        "https://example.org/a b",  # space
        "https://example.org/<x>",
        'https://example.org/x"',
        "https://example.org/x> } ; DROP ALL #",
        "https://example.org/{x}",
        "https://example.org/x\ny",  # newline inside
        "<https://example.org/x>",
        "uu:Pa sal",
        "uu:Pasal>",
        "uu:Pasal?x=1",
        "https://" + "x" * 500,
    ],
)
def test_invalid_identifiers(value):
    with pytest.raises(InvalidEntityIdentifierError):
        resolve_identifier(value)


def test_unvalidated_iri_cannot_reach_a_template():
    with pytest.raises(InvalidEntityIdentifierError):
        QUERIES.outgoing("https://x> } ; DROP ALL #")
    with pytest.raises(InvalidEntityIdentifierError):
        QUERIES.list(None, "uu:Pasal", 10, 0)  # templates take resolved IRIs only


@pytest.mark.parametrize(
    ("iri", "name"),
    [
        ("http://www.w3.org/1999/02/22-rdf-syntax-ns#type", "rdf:type"),
        ("https://example.org/uu/ontology#teks", "uu:teks"),
        ("https://example.org/uu/data/2022/27/penjelasan/umum", "doc:penjelasan/umum"),
        ("http://www.wikidata.org/entity/Q1", None),
        ("https://example.org/uu/ontology#", None),  # the namespace itself
    ],
)
def test_compact_iri(iri, name):
    assert compact_iri(iri) == name
