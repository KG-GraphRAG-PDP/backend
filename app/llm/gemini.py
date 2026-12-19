"""Gemini chat-model construction and a small async call helper."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from typing import Any, TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ValidationError

from app.core.config import LLMRole, Settings
from app.core.errors import LLMError

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)


def build_chat_model(settings: Settings, role: LLMRole) -> ChatGoogleGenerativeAI:
    cfg = settings.gemini
    if cfg.api_key is None or not cfg.api_key.get_secret_value():
        raise LLMError("GEMINI__API_KEY is not set")
    model = cfg.model_for(role)
    if not model:
        raise LLMError(f"GEMINI__MODEL is not set (no model for the {role} step)")
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=cfg.api_key,
        # Passed explicitly: None means "Gemini's own default", not LangChain's 0.7.
        temperature=cfg.temperature,
        reasoning_effort=cfg.reasoning_effort,
        timeout=cfg.timeout_s,
        max_retries=cfg.max_retries,
    )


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


async def ainvoke_text(
    llm: BaseChatModel,
    messages: Sequence[BaseMessage],
    *,
    purpose: str,
    timeout_s: float | None = None,
) -> str:
    """Call the model and return its text; any failure becomes ``LLMError``.

    ``timeout_s`` bounds the whole call, including the client's own retries, so a slow or
    overloaded model surfaces as a clear error instead of an opaque outer timeout.
    """
    model = getattr(llm, "model", None) or getattr(llm, "_llm_type", "model")
    started = time.perf_counter()
    try:
        response = await asyncio.wait_for(llm.ainvoke(list(messages)), timeout=timeout_s)
    except TimeoutError as exc:
        raise LLMError(
            f"{purpose}: {model} did not respond within {timeout_s:.0f}s "
            "(the model may be overloaded; try again or set GEMINI__REASONING_EFFORT=low)"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - provider SDKs raise many unrelated types
        raise LLMError(f"{purpose}: {model}: {type(exc).__name__}: {exc}") from exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    usage = getattr(response, "usage_metadata", None) or {}
    logger.info(
        "LLM %s (%s) answered in %.0f ms, tokens in=%s out=%s",
        purpose,
        model,
        elapsed_ms,
        usage.get("input_tokens"),
        usage.get("output_tokens"),
    )
    text = message_text(response).strip()
    if not text:
        raise LLMError(f"{purpose}: {model} returned an empty response")
    return text


async def ainvoke_structured(
    llm: BaseChatModel,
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
    model = getattr(llm, "model", None) or getattr(llm, "_llm_type", "model")
    try:
        structured = llm.with_structured_output(schema, include_raw=True)
    except NotImplementedError as exc:
        raise LLMError(f"{purpose}: {model} does not support structured output") from exc
    started = time.perf_counter()
    try:
        output = await asyncio.wait_for(structured.ainvoke(list(messages)), timeout=timeout_s)
    except TimeoutError as exc:
        raise LLMError(
            f"{purpose}: {model} did not respond within {timeout_s:.0f}s "
            "(the model may be overloaded; try again or set GEMINI__REASONING_EFFORT=low)"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - provider SDKs raise many unrelated types
        raise LLMError(f"{purpose}: {model}: {type(exc).__name__}: {exc}") from exc
    raw = output.get("raw") if isinstance(output, dict) else None
    usage = getattr(raw, "usage_metadata", None) or {}
    logger.info(
        "LLM %s (%s) answered in %.0f ms, tokens in=%s out=%s",
        purpose,
        model,
        (time.perf_counter() - started) * 1000,
        usage.get("input_tokens"),
        usage.get("output_tokens"),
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
