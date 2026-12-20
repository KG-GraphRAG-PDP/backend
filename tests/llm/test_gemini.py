from __future__ import annotations

import pytest
from google.genai.errors import ClientError
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import SecretStr

from app.core.config import GeminiSettings, Settings
from app.core.errors import LLMError
from app.llm.gemini import GeminiFallback, ainvoke_text, build_chat_model, message_text
from tests.fakes import ScriptedChatModel


def settings(**gemini) -> Settings:
    return Settings(_env_file=None, gemini=GeminiSettings(**gemini))


def test_message_text_normalises_parts():
    assert message_text(AIMessage(content="plain")) == "plain"
    parts = [
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "SELECT "},
        "* WHERE { ?s ?p ?o }",
    ]
    assert message_text(AIMessage(content=parts)) == "SELECT * WHERE { ?s ?p ?o }"


def test_build_requires_api_key():
    with pytest.raises(LLMError, match="GEMINI__API_KEY"):
        build_chat_model(settings(), "sparql")
    with pytest.raises(LLMError):
        build_chat_model(settings(api_key=""), "sparql")


def test_build_uses_role_models_and_options():
    cfg = settings(
        api_key="AIza-secret-test-key",
        model="gemini-base",
        sparql_model="gemini-sparql",
        timeout_s=12,
        max_retries=1,
    )
    sparql = build_chat_model(cfg, "sparql")
    synth = build_chat_model(cfg, "synthesizer")
    assert sparql.model.endswith("gemini-sparql")
    assert synth.model.endswith("gemini-base")
    assert sparql.timeout == 12 and sparql.max_retries == 1
    assert sparql.temperature is None  # provider default, not LangChain's 0.7
    assert "AIza-secret-test-key" not in repr(cfg)
    assert "AIza-secret-test-key" not in repr(sparql)


def test_blank_env_values_mean_unset(monkeypatch):
    monkeypatch.setenv("GEMINI__API_KEY", "")
    monkeypatch.setenv("GEMINI__TEMPERATURE", "")
    monkeypatch.setenv("GEMINI__SPARQL_MODEL", "")
    cfg = Settings(_env_file=None).gemini
    assert cfg.api_key is None and cfg.temperature is None
    assert cfg.model_for("sparql") == cfg.model


def test_build_reads_ordered_fallbacks_from_env_and_deduplicates(monkeypatch):
    monkeypatch.setenv("GEMINI__FALLBACK_MODELS", '["gemini-b", "models/gemini-a", "gemini-b"]')
    cfg = Settings(_env_file=None)
    cfg.gemini.api_key = SecretStr("key")
    cfg.gemini.model = "gemini-a"
    pool = build_chat_model(cfg, "planner")

    assert isinstance(pool, GeminiFallback)
    names = [model.model.removeprefix("models/") for model in pool.models]
    assert names == ["gemini-a", "gemini-b"]


async def test_rate_limit_falls_back_through_wrapped_provider_error():
    error = RuntimeError("provider error")
    error.__cause__ = ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})
    primary = ScriptedChatModel(responses=[error])
    backup = ScriptedChatModel(responses=["ok"])

    text = await ainvoke_text(
        GeminiFallback((primary, backup)), [HumanMessage("hi")], purpose="test fallback"
    )

    assert text == "ok"
    assert len(primary.calls) == len(backup.calls) == 1


async def test_non_rate_limit_does_not_use_backup():
    primary = ScriptedChatModel(responses=[ClientError(403, {"error": {"status": "DENIED"}})])
    backup = ScriptedChatModel(responses=["ok"])
    with pytest.raises(LLMError, match="ClientError"):
        await ainvoke_text(
            GeminiFallback((primary, backup)), [HumanMessage("hi")], purpose="test fallback"
        )
    assert not backup.calls


async def test_fallback_exhaustion_attempts_each_model_once():
    primary = ScriptedChatModel(
        model="gemini-a", responses=[ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})]
    )
    backup = ScriptedChatModel(
        model="gemini-b", responses=[ClientError(429, {"error": {"status": "RESOURCE_EXHAUSTED"}})]
    )
    with pytest.raises(LLMError, match=r"rate limit \(429\) on gemini-a, gemini-b"):
        await ainvoke_text(
            GeminiFallback((primary, backup)), [HumanMessage("hi")], purpose="test fallback"
        )
    assert len(primary.calls) == len(backup.calls) == 1


async def test_ainvoke_text_wraps_errors_and_empty_replies():
    with pytest.raises(LLMError, match="purpose-x: scripted: RuntimeError: boom"):
        await ainvoke_text(
            ScriptedChatModel(responses=[RuntimeError("boom")]),
            [HumanMessage("hi")],
            purpose="purpose-x",
        )
    with pytest.raises(LLMError, match="empty response"):
        await ainvoke_text(ScriptedChatModel(responses=["  "]), [HumanMessage("hi")], purpose="p")


async def test_ainvoke_text_timeout_names_model_and_purpose():
    slow = ScriptedChatModel(responses=["late"], delay_s=1.0)
    with pytest.raises(LLMError, match=r"SPARQL generation: scripted did not respond within 0s"):
        await ainvoke_text(slow, [HumanMessage("hi")], purpose="SPARQL generation", timeout_s=0.05)


def test_reasoning_effort_setting(monkeypatch):
    monkeypatch.setenv("GEMINI__REASONING_EFFORT", "low")
    cfg = Settings(_env_file=None)
    assert cfg.gemini.reasoning_effort == "low"
    model = build_chat_model(
        Settings(
            _env_file=None,
            gemini=GeminiSettings(api_key="x-key", model="m", reasoning_effort="low"),
        ),
        "sparql",
    )
    assert model.reasoning_effort == "low"
    monkeypatch.setenv("GEMINI__REASONING_EFFORT", "")
    assert Settings(_env_file=None).gemini.reasoning_effort is None


def test_missing_model_is_an_llm_error():
    settings = Settings(_env_file=None, gemini=GeminiSettings(api_key="x-key"))
    with pytest.raises(LLMError, match="GEMINI__MODEL is not set"):
        build_chat_model(settings, "planner")


def test_role_model_override_without_default_model():
    settings = Settings(
        _env_file=None, gemini=GeminiSettings(api_key="x-key", planner_model="planner-m")
    )
    assert build_chat_model(settings, "planner").model.endswith("planner-m")
    with pytest.raises(LLMError, match="sparql step"):
        build_chat_model(settings, "sparql")
