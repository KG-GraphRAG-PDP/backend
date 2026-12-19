from __future__ import annotations

import json
import time

import pytest

from app.core.errors import AllSourcesFailedError, LLMError
from app.pipeline.models import QueryPlan, SourceTask
from app.pipeline.orchestrator import OUT_OF_SCOPE, GraphRAGPipeline, format_references
from app.pipeline.planner import (
    GraphDBOnlyPlanner,
    LLMPlanner,
    detect_language,
    validate_plan,
)
from app.pipeline.retriever import Retriever
from app.pipeline.synthesizer import NOT_FOUND, Synthesizer, extract_citations
from app.sources.base import SourceRegistry
from tests.fakes import FakeSource, ScriptedChatModel

QUESTION = "Apa saja kewajiban Prosesor Data Pribadi?"
P51 = "https://example.org/uu/data/2022/27/pasal/51/ayat/1"
P52 = "https://example.org/uu/data/2022/27/pasal/52"


class FixedPlanner:
    def __init__(self, plan: QueryPlan) -> None:
        self._plan = plan

    async def plan(self, question: str) -> QueryPlan:
        return self._plan


def build(sources, llm, *, planner=None, timeout_s=5.0) -> GraphRAGPipeline:
    registry = SourceRegistry()
    for source in sources:
        registry.register(source)
    return GraphRAGPipeline(
        planner=planner or GraphDBOnlyPlanner(),
        retriever=Retriever(registry, timeout_s=timeout_s),
        synthesizer=Synthesizer(llm),
        registry=registry,
    )


async def test_graphdb_only_happy_path():
    source = FakeSource(items=[(P51, "teks: wajib ..."), (P52, "teks: berlaku juga ...")])
    llm = ScriptedChatModel(responses=["Prosesor wajib ... [G2]. Lihat juga [G1] dan [G2]."])
    answer = await build([source], llm).run(QUESTION)

    assert source.tasks == [SourceTask(source="graphdb", sub_question=QUESTION)]
    assert [r.ref_id for r in answer.references] == ["G2", "G1"]  # first-citation order
    assert answer.references[0].uri == P52
    assert answer.plan.language == "id"
    assert answer.results[0].items[0].ref_id == "G1"
    prompt = llm.prompt_text()
    assert "[G1] <" + P51 + ">" in prompt and QUESTION in prompt


async def test_unknown_citation_is_dropped():
    llm = ScriptedChatModel(responses=["Jawaban [G1] dan [G7] serta [W3]."])
    answer = await build([FakeSource(items=[(P51, "t")])], llm).run(QUESTION)
    assert [r.ref_id for r in answer.references] == ["G1"]
    assert "[G7]" not in answer.text and "[W3]" not in answer.text
    assert answer.text.split("\n\n")[0] == "Jawaban [G1] dan serta."


async def test_empty_results_say_not_found_without_llm():
    llm = ScriptedChatModel(responses=[])
    answer = await build([FakeSource(items=[])], llm).run(QUESTION)
    assert answer.text == NOT_FOUND["id"]
    assert answer.references == []
    assert llm.calls == []


async def test_all_sources_failed_raises():
    with pytest.raises(AllSourcesFailedError, match="graphdb: GraphDB down"):
        await build([FakeSource(error="GraphDB down")], ScriptedChatModel()).run(QUESTION)


async def test_source_exception_becomes_error_result():
    pipeline = build([FakeSource(raises=RuntimeError("boom"))], ScriptedChatModel())
    with pytest.raises(AllSourcesFailedError) as excinfo:
        await pipeline.run(QUESTION)
    assert "RuntimeError: boom" in excinfo.value.errors["graphdb"]


async def test_source_timeout():
    pipeline = build([FakeSource(delay_s=1.0)], ScriptedChatModel(), timeout_s=0.05)
    with pytest.raises(AllSourcesFailedError, match="timed out after 0.05s"):
        await pipeline.run(QUESTION)


async def test_one_failing_source_still_answers():
    graphdb = FakeSource(items=[(P51, "t")])
    other = FakeSource("wikidata", "W", error="timeout")
    plan = QueryPlan(
        intent="mixed",
        language="en",
        tasks=[
            SourceTask(source="graphdb", sub_question="kewajiban prosesor"),
            SourceTask(source="wikidata", sub_question="effective date"),
        ],
    )
    llm = ScriptedChatModel(responses=["The processor must ... [G1]."])
    answer = await build([graphdb, other], llm, planner=FixedPlanner(plan)).run("q?")
    assert [r.error for r in answer.results] == [None, "timeout"]
    assert [r.ref_id for r in answer.references] == ["G1"]
    assert "wikidata: unavailable — timeout" in llm.prompt_text()


async def test_out_of_scope_skips_retrieval():
    source = FakeSource(items=[(P51, "t")])
    plan = QueryPlan(intent="out_of_scope", language="en", tasks=[])
    answer = await build([source], ScriptedChatModel(), planner=FixedPlanner(plan)).run("weather?")
    assert answer.text == OUT_OF_SCOPE["en"]
    assert answer.results == [] and source.tasks == []


async def test_synthesizer_llm_error_propagates():
    llm = ScriptedChatModel(responses=[RuntimeError("503 from Gemini")])
    with pytest.raises(LLMError, match="503 from Gemini"):
        await build([FakeSource(items=[(P51, "t")])], llm).run(QUESTION)


def test_validate_plan_drops_unknown_and_falls_back():
    plan = QueryPlan(
        intent="norm_lookup",
        language="id",
        tasks=[SourceTask(source="dbpedia", sub_question="x")],
    )
    fixed = validate_plan(plan, "pertanyaan asli", ["graphdb"])
    assert fixed.tasks == [SourceTask(source="graphdb", sub_question="pertanyaan asli")]


@pytest.mark.parametrize(
    ("question", "language"),
    [
        ("Apa saja kewajiban Prosesor Data Pribadi?", "id"),
        ("Apa yang dimaksud dengan Data Pribadi?", "id"),
        ("What are the obligations of a data processor?", "en"),
        ("Which sanctions apply to the controller?", "en"),
        ("Pasal 20", "id"),
    ],
)
def test_detect_language(question, language):
    assert detect_language(question) == language


def test_extract_citations_order_and_dedup():
    text, cited = extract_citations("a [G2] b [G1] c [G2] d [X1].", {"G1", "G2"})
    assert cited == ["G2", "G1"]
    assert text == "a [G2] b [G1] c [G2] d."


def plan_json(intent: str, language: str, *tasks: tuple[str, str]) -> str:
    return json.dumps(
        {
            "intent": intent,
            "language": language,
            "tasks": [{"source": s, "sub_question": q} for s, q in tasks],
        }
    )


W_SIGNATORY = "http://www.wikidata.org/entity/Q3318231"


def two_sources(delay_s: float = 0.0):
    graphdb = FakeSource(items=[(P51, "teks: wajib ...")], delay_s=delay_s)
    wikidata = FakeSource(
        "wikidata", "W", items=[(W_SIGNATORY, "penanda tangan: Joko Widodo")], delay_s=delay_s
    )
    return graphdb, wikidata


# -- LLM planner ------------------------------------------------------------------------------


async def test_llm_planner_routes_mixed_question_to_both_sources():
    graphdb, wikidata = two_sources()
    planner_llm = ScriptedChatModel(
        responses=[
            plan_json(
                "mixed",
                "en",
                ("graphdb", "Apa kewajiban Pengendali Data Pribadi?"),
                ("wikidata", "Who signed UU PDP?"),
            )
        ]
    )
    registry_sources = "- graphdb: fake graphdb\n- wikidata: fake wikidata"
    planner = LLMPlanner(planner_llm, sources=registry_sources)
    llm = ScriptedChatModel(responses=["The controller must ... [G1]. It was signed by ... [W1]."])
    answer = await build([graphdb, wikidata], llm, planner=planner).run("Who signed it and ...?")

    assert answer.plan.intent == "mixed" and answer.plan.language == "en"
    assert graphdb.tasks == [
        SourceTask(source="graphdb", sub_question=answer.plan.tasks[0].sub_question)
    ]
    assert wikidata.tasks[0].sub_question == "Who signed UU PDP?"
    assert [r.ref_id for r in answer.references] == ["G1", "W1"]
    prompt = planner_llm.prompt_text()
    assert registry_sources in prompt and "Who signed it and ...?" in prompt


async def test_llm_planner_out_of_scope():
    source = FakeSource(items=[(P51, "t")])
    planner = LLMPlanner(
        ScriptedChatModel(responses=[plan_json("out_of_scope", "id")]), sources="-"
    )
    answer = await build([source], ScriptedChatModel(), planner=planner).run("Resep nasi goreng?")
    assert answer.plan.intent == "out_of_scope"
    assert answer.text == OUT_OF_SCOPE["id"]
    assert source.tasks == []


@pytest.mark.parametrize(
    "reply",
    ["not json at all", '{"intent": "weather", "language": "id", "tasks": []}', '{"tasks": 3}'],
)
async def test_llm_planner_falls_back_to_graphdb_on_unusable_output(reply):
    planner = LLMPlanner(ScriptedChatModel(responses=[reply]), sources="-")
    plan = await planner.plan(QUESTION)
    assert plan.tasks == [SourceTask(source="graphdb", sub_question=QUESTION)]
    assert plan.language == "id"


async def test_llm_planner_call_failure_raises_llm_error():
    planner = LLMPlanner(ScriptedChatModel(responses=[RuntimeError("503 overloaded")]), sources="-")
    with pytest.raises(LLMError, match="planning: .*503 overloaded"):
        await build([FakeSource(items=[(P51, "t")])], ScriptedChatModel(), planner=planner).run(
            QUESTION
        )


async def test_llm_planner_timeout_raises_llm_error():
    llm = ScriptedChatModel(responses=[plan_json("norm_lookup", "id")], delay_s=1.0)
    with pytest.raises(LLMError, match="did not respond within"):
        await LLMPlanner(llm, sources="-", timeout_s=0.05).plan(QUESTION)


async def test_plan_for_unregistered_wikidata_falls_back_to_graphdb():
    # e.g. WIKIDATA__USER_AGENT not set: the wikidata task is dropped
    source = FakeSource(items=[(P51, "t")])
    planner = LLMPlanner(
        ScriptedChatModel(
            responses=[plan_json("document_metadata", "id", ("wikidata", "Kapan disahkan?"))]
        ),
        sources="-",
    )
    llm = ScriptedChatModel(responses=["Jawaban [G1]."])
    answer = await build([source], llm, planner=planner).run("Kapan UU PDP disahkan?")
    assert source.tasks == [SourceTask(source="graphdb", sub_question="Kapan UU PDP disahkan?")]
    assert [r.source for r in answer.results] == ["graphdb"]


def test_validate_plan_keeps_one_task_per_source():
    plan = QueryPlan(
        intent="mixed",
        language="id",
        tasks=[
            SourceTask(source="graphdb", sub_question="a"),
            SourceTask(source="wikidata", sub_question="b"),
            SourceTask(source="graphdb", sub_question="c"),
        ],
    )
    fixed = validate_plan(plan, "q", ["graphdb", "wikidata"])
    assert [(t.source, t.sub_question) for t in fixed.tasks] == [
        ("graphdb", "a"),
        ("wikidata", "b"),
    ]


# -- parallel retrieval ---------------------------------------------------------------------


async def test_sources_are_queried_in_parallel():
    graphdb, wikidata = two_sources(delay_s=0.3)
    plan = QueryPlan(
        intent="mixed",
        language="id",
        tasks=[
            SourceTask(source="graphdb", sub_question="a"),
            SourceTask(source="wikidata", sub_question="b"),
        ],
    )
    llm = ScriptedChatModel(responses=["Jawaban [G1] [W1]."])
    started = time.perf_counter()
    answer = await build([graphdb, wikidata], llm, planner=FixedPlanner(plan)).run("q")
    elapsed = time.perf_counter() - started
    assert elapsed < 0.5  # sequential would take >= 0.6 s
    assert [r.source for r in answer.results] == ["graphdb", "wikidata"]  # plan order kept


async def test_slow_source_times_out_while_other_answers():
    graphdb = FakeSource(items=[(P51, "t")])
    wikidata = FakeSource("wikidata", "W", items=[(W_SIGNATORY, "t")], delay_s=1.0)
    plan = QueryPlan(
        intent="mixed",
        language="id",
        tasks=[
            SourceTask(source="graphdb", sub_question="a"),
            SourceTask(source="wikidata", sub_question="b"),
        ],
    )
    llm = ScriptedChatModel(responses=["Jawaban [G1]."])
    answer = await build([graphdb, wikidata], llm, planner=FixedPlanner(plan), timeout_s=0.1).run(
        "q"
    )
    assert [r.error for r in answer.results] == [None, "timed out after 0.1s"]
    assert [r.ref_id for r in answer.references] == ["G1"]


# -- reference list in the answer ----------------------------------------------------------


async def test_answer_ends_with_reference_list_grouped_by_source():
    graphdb, wikidata = two_sources()
    plan = QueryPlan(
        intent="mixed",
        language="id",
        tasks=[
            SourceTask(source="graphdb", sub_question="a"),
            SourceTask(source="wikidata", sub_question="b"),
        ],
    )
    llm = ScriptedChatModel(responses=["Ditandatangani oleh ... [W1]. Prosesor wajib ... [G1].\n"])
    answer = await build([graphdb, wikidata], llm, planner=FixedPlanner(plan)).run("q")
    body, references = answer.text.split("\n\n", 1)
    assert body == "Ditandatangani oleh ... [W1]. Prosesor wajib ... [G1]."
    assert references == (
        "**Referensi**\n"
        "Fake wikidata:\n"
        f"- [W1] label 1 — {W_SIGNATORY}\n"
        "Fake graphdb:\n"
        f"- [G1] label 1 — {P51}"
    )


async def test_english_answer_uses_english_heading():
    llm = ScriptedChatModel(responses=["The processor must ... [G1]."])
    answer = await build([FakeSource(items=[(P51, "t")])], llm).run("What must the processor do?")
    assert "\n\n**References**\nFake graphdb:\n" in answer.text


async def test_no_reference_list_without_citations():
    llm = ScriptedChatModel(responses=["Tidak ada kutipan."])
    answer = await build([FakeSource(items=[(P51, "t")])], llm).run(QUESTION)
    assert answer.text == "Tidak ada kutipan."


def test_reference_labels_are_shortened_and_optional():
    from app.pipeline.models import ContextItem

    registry = SourceRegistry()
    registry.register(FakeSource())
    items = [
        ContextItem(ref_id="G1", source="graphdb", uri=P51, label="x " * 200, text="t"),
        ContextItem(ref_id="G2", source="graphdb", uri=P52, label=None, text="t"),
    ]
    lines = format_references(items, registry, "id").splitlines()
    assert len(lines[2]) < 200 and lines[2].endswith(f"… — {P51}")
    assert lines[3] == f"- [G2] {P52}"


@pytest.mark.parametrize(
    ("text", "cleaned", "cited"),
    [
        ("A [G1, G2].", "A [G1, G2].", ["G1", "G2"]),
        ("A [G2; W1] B [G1].", "A [G2; W1] B [G1].", ["G2", "W1", "G1"]),
        ("A [G1, G9].", "A [G1].", ["G1"]),  # unknown id dropped from the group
        ("A [G8, G9].", "A.", []),  # whole group unknown
        ("A [ G1 ,G2 ].", "A [ G1 ,G2 ].", ["G1", "G2"]),
        ("Pasal [1] and [a, b] stay.", "Pasal [1] and [a, b] stay.", []),  # not citations
    ],
)
def test_extract_grouped_citations(text, cleaned, cited):
    assert extract_citations(text, {"G1", "G2", "W1"}) == (cleaned, cited)
