from __future__ import annotations

import pytest

from app.sparql.results import Term, parse_ask_json, parse_select_json, rows_to_strings

XSD_INT = "http://www.w3.org/2001/XMLSchema#integer"

PAYLOAD = {
    "head": {"vars": ["uri", "plain", "teks", "n", "node", "missing"]},
    "results": {
        "bindings": [
            {
                "uri": {"type": "uri", "value": "https://example.org/uu/data/2022/27/pasal/51"},
                "plain": {"type": "literal", "value": "Pasal 51"},
                "teks": {
                    "type": "literal",
                    "value": "Prosesor Data Pribadi wajib",
                    "xml:lang": "id",
                },
                "n": {"type": "literal", "value": "42", "datatype": XSD_INT},
                "node": {"type": "bnode", "value": "b0"},
            }
        ]
    },
}


@pytest.fixture
def row() -> dict[str, Term]:
    rows = parse_select_json(PAYLOAD)
    assert len(rows) == 1
    return rows[0]


def test_uri(row):
    assert row["uri"] == Term("https://example.org/uu/data/2022/27/pasal/51", "uri")


def test_plain_literal(row):
    assert row["plain"] == Term("Pasal 51", "literal", lang=None, datatype=None)


def test_lang_id_literal(row):
    assert row["teks"] == Term("Prosesor Data Pribadi wajib", "literal", lang="id")


def test_typed_literal(row):
    assert row["n"] == Term("42", "literal", datatype=XSD_INT)


def test_legacy_typed_literal_spelling():
    rows = parse_select_json(
        {
            "results": {
                "bindings": [{"n": {"type": "typed-literal", "value": "1", "datatype": XSD_INT}}]
            }
        }
    )
    assert rows[0]["n"] == Term("1", "literal", datatype=XSD_INT)


def test_bnode(row):
    assert row["node"] == Term("b0", "bnode")


def test_unbound_variable_is_absent(row):
    assert "missing" not in row


def test_rows_to_strings():
    assert rows_to_strings(parse_select_json(PAYLOAD)) == [
        {
            "uri": "https://example.org/uu/data/2022/27/pasal/51",
            "plain": "Pasal 51",
            "teks": "Prosesor Data Pribadi wajib",
            "n": "42",
            "node": "b0",
        }
    ]


def test_not_a_select_document():
    with pytest.raises(ValueError):
        parse_select_json({"boolean": True})


def test_parse_ask():
    assert parse_ask_json({"head": {}, "boolean": False}) is False
    with pytest.raises(ValueError):
        parse_ask_json({"results": {"bindings": []}})
