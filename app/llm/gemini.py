"""Gemini chat-model construction and a small async call helper."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.core.config import LLMRole, Settings
from app.core.errors import LLMError

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class GeminiFallback:
    models: tuple[BaseChatModel, ...]


ChatModel = BaseChatModel | GeminiFallback


def build_chat_model(settings: Settings, role: LLMRole) -> ChatModel:
    cfg = settings.gemini
    if cfg.api_key is None or not cfg.api_key.get_secret_value():
        raise LLMError("GEMINI__API_KEY is not set")
    model = (cfg.model_for(role) or "").strip().removeprefix("models/")
    if not model:
        raise LLMError(f"GEMINI__MODEL is not set (no model for the {role} step)")
    backups = (name.strip().removeprefix("models/") for name in cfg.fallback_models)
    names = dict.fromkeys((model, *filter(None, backups)))
    models = tuple(
        ChatGoogleGenerativeAI(
            model=name,
            google_api_key=cfg.api_key,
            # Passed explicitly: None means "Gemini's own default", not LangChain's 0.7.
            temperature=cfg.temperature,
            reasoning_effort=cfg.reasoning_effort,
            timeout=cfg.timeout_s,
            max_retries=cfg.max_retries,
        )
        for name in names
    )
    return models[0] if len(models) == 1 else GeminiFallback(models)


def message_text(message: Any) -> str:
    """Normalise model output to plain text (content may be a list of typed parts)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


def _is_rate_limited(exc: BaseException) -> bool:
    # LangChain wraps the provider error and retains it as the cause.
    error: BaseException | None = exc
    while error is not None:
        if (
            getattr(error, "code", None) == 429
            or getattr(error, "status_code", None) == 429
            or getattr(error, "status", None) == "RESOURCE_EXHAUSTED"
            or getattr(getattr(error, "response", None), "status_code", None) == 429
        ):
            return True
        error = error.__cause__
    return False


async def _invoke(
    llm: ChatModel,
    messages: Sequence[BaseMessage],
    *,
    purpose: str,
    timeout_s: float | None,
    schema: type[BaseModel] | None = None,
) -> tuple[Any, str | None]:
    """Try the configured models in order on rate limits under one shared deadline."""
    candidates = llm.models if isinstance(llm, GeminiFallback) else (llm,)
    started = time.perf_counter()
    limited_models: list[str] = []
    for candidate in candidates:
        configured_model = getattr(candidate, "model", None)
        model = configured_model or candidate._llm_type
        try:
            runner = (
                candidate.with_structured_output(schema, include_raw=True) if schema else candidate
            )
        except NotImplementedError as exc:
            raise LLMError(f"{purpose}: {model} does not support structured output") from exc
        remaining = None if timeout_s is None else timeout_s - (time.perf_counter() - started)
        try:
            response = await asyncio.wait_for(runner.ainvoke(list(messages)), timeout=remaining)
        except TimeoutError as exc:
            duration = f" within {timeout_s:.0f}s" if timeout_s is not None else ""
            raise LLMError(
                f"{purpose}: {model} did not respond{duration} "
                "(the model may be overloaded; try again or set GEMINI__REASONING_EFFORT=low)"
            ) from exc
        except Exception as exc:  # noqa: BLE001 - provider SDKs raise many unrelated types
            if not _is_rate_limited(exc):
                raise LLMError(f"{purpose}: {model}: {type(exc).__name__}: {exc}") from exc
            limited_models.append(model)
            if len(limited_models) == len(candidates):
                names = ", ".join(limited_models)
                raise LLMError(f"{purpose}: Gemini rate limit (429) on {names}") from exc
            logger.warning(
                "LLM %s (%s) hit rate limit (429), trying the next model", purpose, model
            )
            continue

        raw = response.get("raw") if isinstance(response, dict) else response
        usage = getattr(raw, "usage_metadata", None) or {}
        logger.info(
            "LLM %s (%s) answered in %.0f ms, tokens in=%s out=%s",
            purpose,
            model,
            (time.perf_counter() - started) * 1000,
            usage.get("input_tokens"),
            usage.get("output_tokens"),
        )
        return response, configured_model.removeprefix("models/") if configured_model else None

    raise LLMError(f"{purpose}: no Gemini models configured")


async def ainvoke_text_with_model(
    llm: ChatModel,
    messages: Sequence[BaseMessage],
    *,
    purpose: str,
    timeout_s: float | None = None,
) -> tuple[str, str | None]:
    response, model = await _invoke(llm, messages, purpose=purpose, timeout_s=timeout_s)
    text = message_text(response).strip()
    if not text:
        raise LLMError(f"{purpose}: {model or 'model'} returned an empty response")
    return text, model


async def ainvoke_text(
    llm: ChatModel,
    messages: Sequence[BaseMessage],
    *,
    purpose: str,
    timeout_s: float | None = None,
) -> str:
    text, _ = await ainvoke_text_with_model(llm, messages, purpose=purpose, timeout_s=timeout_s)
    return text


async def ainvoke_structured(
    llm: ChatModel,
    schema: type[ModelT],
    messages: Sequence[BaseMessage],
    *,
    purpose: str,
    timeout_s: float | None = None,
) -> tuple[ModelT | None, str | None]:
    """Call the model with structured output (Gemini: native JSON schema).

    Returns ``(parsed, None)``, or ``(None, reason)`` when the model answered but the output
    does not fit ``schema``, so callers can fall back. A failed call raises ``LLMError``.
    """
    output, _ = await _invoke(
        llm, messages, purpose=purpose, timeout_s=timeout_s, schema=schema
    )
    parsed = output.get("parsed") if isinstance(output, dict) else output
    if isinstance(parsed, schema):
        return parsed, None
    error = output.get("parsing_error") if isinstance(output, dict) else None
    if isinstance(parsed, dict):  # some providers return a dict; validate it ourselves
        try:
            return schema.model_validate(parsed), None
        except ValidationError as exc:
            error = exc
    reason = f"{type(error).__name__}: {error}" if error else "no structured output"
    return None, reason[:500]
