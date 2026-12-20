from __future__ import annotations

import json
from urllib.parse import parse_qs

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from google.genai.errors import ClientError
from rdflib import Graph

from app.api.deps import get_pipeline
from app.core.errors import AllSourcesFailedError, LLMError
from app.llm.gemini import GeminiFallback
from app.main import create_app
from app.sources.graphdb.connection import (
    ASK_NONEMPTY,
    ASK_UU_PDP,
    COUNT_TRIPLES,
    load_ontology_query,
)
from tests.conftest import ENDPOINT, make_settings
from tests.fakes import ScriptedChatModel
from tests.sources.test_graphdb_connection import count_json
from tests.sources.test_graphdb_source import ROWS_JSON, SCHEMA_TTL, VALID

ONTOLOGY_QUERY = load_ontology_query()
QUESTION = "Apa saja kewajiban Prosesor Data Pribadi?"


def graphdb_handler(request: httpx.Request) -> httpx.Response:
    query = parse_qs(request.content.decode())["query"][0]
    if query in (ASK_NONEMPTY, ASK_UU_PDP):
        return httpx.Response(200, json={"head": {}, "boolean": True})
    if query == COUNT_TRIPLES:
        return httpx.Response(200, json=count_json(6196))
    if query == ONTOLOGY_QUERY:
        return httpx.Response(200, text=SCHEMA_TTL, headers={"content-type": "text/turtle"})
    return httpx.Response(200, json=ROWS_JSON)  # the generated SELECT


@pytest.fixture
def gdb():
    with respx.mock(assert_all_called=False) as mock:
        mock.post(ENDPOINT).mock(side_effect=graphdb_handler)
        yield mock


def plan_json(intent: str, language: str, *tasks: tuple[str, str]) -> str:
    return json.dumps(
        {
            "intent": intent,
            "language": language,
            "tasks": [{"source": s, "sub_question": q} for s, q in tasks],
        }
    )


GRAPHDB_PLAN = plan_json("norm_lookup", "id", ("graphdb", QUESTION))


def app_with_llms(sparql: list, synthesizer: list, planner: list | None = None, settings=None):
    llms = {
        "planner": ScriptedChatModel(responses=planner if planner is not None else [GRAPHDB_PLAN]),
        "sparql": ScriptedChatModel(responses=sparql),
        "synthesizer": ScriptedChatModel(responses=synthesizer),
    }
    settings = settings or make_settings()
    return create_app(settings, llm_factory=lambda role: llms[role]), llms


def test_query_end_to_end(gdb):
    app, llms = app_with_llms(
        [VALID], ["Prosesor Data Pribadi wajib memproses sesuai perintah Pengendali [G1]."]
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": QUESTION})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == (
        "Prosesor Data Pribadi wajib memproses sesuai perintah Pengendali [G1].\n\n"
        "**Referensi**\n"
        "UU PDP knowledge graph (GraphDB):\n"
        "- [G1] Kewajiban — Pasal 51 ayat (1) — "
        "https://example.org/uu/data/2022/27/pasal/51/ayat/1"
    )
    assert body["intent"] == "norm_lookup"
    assert body["language"] == "id"
    assert body["model"] == make_settings().gemini.model
    assert body["references"] == [
        {
            "ref_id": "G1",
            "source": "graphdb",
            "uri": "https://example.org/uu/data/2022/27/pasal/51/ayat/1",
            "label": "Kewajiban — Pasal 51 ayat (1)",
        }
    ]
    [source] = body["sources"]
    assert source["name"] == "graphdb"
    assert source["row_count"] == 1 and len(source["rows"]) == 1
    assert source["error"] is None
    assert source["sparql"].rstrip().endswith("LIMIT 100")
    assert response.headers["x-request-id"]
    assert QUESTION in llms["sparql"].prompt_text()
    assert QUESTION in llms["planner"].prompt_text()


def test_query_completes_a_notice_recipient_list(gdb):
    question = "Kepada siapa pemberitahuan kebocoran data dikirim?"
    ayat = "https://example.org/uu/data/2022/27/pasal/46/ayat/1"
    graph = Graph().parse(
        data=f"""
        @prefix uu: <https://example.org/uu/ontology#> .
        <{ayat}> uu:teks "Pemberitahuan dikirim kepada:"@id ;
            uu:has_part <{ayat}/huruf/a>, <{ayat}/huruf/b> .
        <{ayat}/huruf/a> a uu:Huruf ; uu:teks "Subjek Data Pribadi"@id ; uu:urutan 1 .
        <{ayat}/huruf/b> a uu:Huruf ; uu:teks "lembaga"@id ; uu:urutan 2 .
        """,
        format="turtle",
    )
    # The generated query already finds one recipient, so only the other should be added.
    generated = f"""SELECT ?ketentuan ?teks WHERE {{
      VALUES ?ketentuan {{ <{ayat}> <{ayat}/huruf/a> }}
      ?ketentuan uu:teks ?teks .
    }} ORDER BY ?ketentuan"""

    def handler(request: httpx.Request) -> httpx.Response:
        query = parse_qs(request.content.decode())["query"][0]
        if query in (ASK_NONEMPTY, ASK_UU_PDP, COUNT_TRIPLES, ONTOLOGY_QUERY):
            return graphdb_handler(request)
        return httpx.Response(200, content=graph.query(query).serialize(format="json"))

    gdb.post(ENDPOINT).mock(side_effect=handler)
    app, llms = app_with_llms(
        [generated],
        ["Pemberitahuan dikirim kepada Subjek Data Pribadi [G2] dan lembaga [G3]."],
        planner=[plan_json("norm_lookup", "id", ("graphdb", question))],
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": question})

    assert response.status_code == 200, response.text
    body = response.json()
    [source] = body["sources"]
    assert source["warning"] is None
    assert "uu:has_part" in source["supporting_sparql"]
    assert [row["ketentuan"] for row in source["rows"]] == [
        ayat, f"{ayat}/huruf/a", f"{ayat}/huruf/b"
    ]
    assert source["rows"][-1]["induk"] == ayat
    assert [ref["uri"] for ref in body["references"]] == [f"{ayat}/huruf/a", f"{ayat}/huruf/b"]
    prompt = llms["synthesizer"].prompt_text()
    assert "teks: Subjek Data Pribadi" in prompt
    assert "teks: lembaga" in prompt


def test_query_switches_models_after_rate_limit_in_each_stage(gdb):
    def models_for(reply: str) -> GeminiFallback:
        quota = ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
        primary = ScriptedChatModel(model="gemini-primary", responses=[quota])
        backup = ScriptedChatModel(model="models/gemini-backup", responses=[reply])
        return GeminiFallback((primary, backup))

    llms = {
        "planner": models_for(GRAPHDB_PLAN),
        "sparql": models_for(VALID),
        "synthesizer": models_for("Jawaban dari graf [G1]."),
    }
    app = create_app(make_settings(), llm_factory=lambda role: llms[role])
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": QUESTION})

    assert response.status_code == 200, response.text
    assert response.json()["model"] == "gemini-backup"
    assert response.json()["references"][0]["ref_id"] == "G1"
    assert all(len(model.calls) == 1 for pool in llms.values() for model in pool.models)


def test_mixed_question_uses_graphdb_and_wikidata(gdb):
    from app.core.config import WikidataSettings
    from tests.sources.test_wikidata_source import USER_AGENT, WDQS, wdqs_ok

    wdqs = gdb.post(WDQS).mock(side_effect=wdqs_ok)
    settings = make_settings()
    settings.wikidata = WikidataSettings(endpoint=WDQS, user_agent=USER_AGENT)
    question = "Siapa yang menandatangani UU PDP dan apa kewajiban Prosesor Data Pribadi?"
    plan = plan_json(
        "mixed",
        "id",
        ("graphdb", "Apa saja kewajiban Prosesor Data Pribadi?"),
        ("wikidata", "Siapa penanda tangan UU PDP?"),
    )
    app, llms = app_with_llms(
        [VALID],
        ["UU PDP ditandatangani oleh Joko Widodo [W8]. Prosesor wajib ... [G1]."],
        planner=[plan],
        settings=settings,
    )
    with TestClient(app) as client:
        body = client.post("/api/v1/query", json={"query": question}).json()

    assert body["intent"] == "mixed"
    assert [s["name"] for s in body["sources"]] == ["graphdb", "wikidata"]
    assert all(s["error"] is None for s in body["sources"])
    assert [(r["ref_id"], r["source"]) for r in body["references"]] == [
        ("W8", "wikidata"),
        ("G1", "graphdb"),
    ]
    assert body["references"][0]["uri"] == "http://www.wikidata.org/entity/Q3318231"
    assert body["answer"].endswith(
        "**Referensi**\n"
        "Wikidata:\n"
        "- [W8] penanda tangan — http://www.wikidata.org/entity/Q3318231\n"
        "UU PDP knowledge graph (GraphDB):\n"
        "- [G1] Kewajiban — Pasal 51 ayat (1) — "
        "https://example.org/uu/data/2022/27/pasal/51/ayat/1"
    )
    synthesis_prompt = llms["synthesizer"].prompt_text()
    assert "[W8] <http://www.wikidata.org/entity/Q3318231> penanda tangan" in synthesis_prompt
    assert "Apa saja kewajiban Prosesor Data Pribadi?" in llms["sparql"].prompt_text()
    assert wdqs.call_count == 2  # card fetched once at startup, then served from cache


def test_include_rows_false(gdb):
    app, _ = app_with_llms([VALID], ["Jawaban [G1]."])
    with TestClient(app) as client:
        body = client.post("/api/v1/query", json={"query": QUESTION, "include_rows": False}).json()
    assert body["sources"][0]["rows"] == []
    assert body["sources"][0]["row_count"] == 1


@pytest.mark.parametrize("query", ["", "ab", "   ab   ", "x" * 1001])
def test_query_length_validation(gdb, query):
    app, _ = app_with_llms([], [])
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"query": query})
    assert response.status_code == 422


def test_missing_api_key_gives_503(gdb):
    app = create_app(make_settings())  # real factory, no GEMINI__API_KEY
    with TestClient(app) as client:
        assert "gemini: GEMINI__API_KEY is not set" in app.state.startup_errors
        response = client.post("/api/v1/query", json={"query": QUESTION})
        health = client.get("/health")
    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "PipelineUnavailableError"
    assert "GEMINI__API_KEY" in body["detail"]
    assert body["request_id"] == response.headers["x-request-id"]
    assert health.status_code == 200  # the rest of the app still works


class RaisingPipeline:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    async def run(self, question: str):
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "status"),
    [
        (AllSourcesFailedError({"graphdb": "GraphDB down"}), 502),
        (LLMError("answer synthesis: quota exceeded"), 502),
    ],
)
def test_error_mapping(gdb, exc, status):
    app, _ = app_with_llms([], [])
    app.dependency_overrides[get_pipeline] = lambda: RaisingPipeline(exc)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/query", json={"query": QUESTION}, headers={"X-Request-ID": "abc-123"}
        )
    assert response.status_code == status
    assert response.json() == {
        "error": type(exc).__name__,
        "detail": str(exc),
        "request_id": "abc-123",
    }
