from __future__ import annotations

import pytest

from app.core.errors import AllSourcesFailedError, LLMError
from app.pipeline.models import QueryPlan, SourceTask
from app.pipeline.orchestrator import OUT_OF_SCOPE, GraphRAGPipeline
from app.pipeline.planner import GraphDBOnlyPlanner, detect_language, validate_plan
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
    assert answer.text == "Jawaban [G1] dan serta."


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
