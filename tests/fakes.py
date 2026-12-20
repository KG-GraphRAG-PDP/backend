"""Test doubles: a scripted chat model and an in-memory knowledge source."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from app.llm.gemini import message_text
from app.pipeline.models import ContextItem, SourceResult, SourceTask


class ScriptedChatModel(BaseChatModel):
    """Returns the scripted replies in order (an Exception entry is raised) and records prompts."""

    responses: list[Any] = Field(default_factory=list)
    model: str | None = None
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    delay_s: float = 0.0  # simulate a slow / overloaded model

    @property
    def _llm_type(self) -> str:
        return "scripted"

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        return self._generate(messages, stop=stop, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        reply = self.responses.pop(0)
        if isinstance(reply, Exception):
            raise reply
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs):
        """Like Gemini's json_schema mode: the scripted reply is the JSON text to parse."""

        def parse(message):
            parsed, error = None, None
            try:
                parsed = schema.model_validate_json(message_text(message))
            except Exception as exc:  # noqa: BLE001
                error = exc
            if include_raw:
                return {"raw": message, "parsed": parsed, "parsing_error": error}
            if error:
                raise error
            return parsed

        return self | RunnableLambda(parse)

    def prompt_text(self, call: int = -1) -> str:
        return "\n".join(str(m.content) for m in self.calls[call])


class FakeSource:
    """KnowledgeSource whose retrieve() returns a canned result, raises, or hangs."""

    def __init__(
        self,
        name: str = "graphdb",
        ref_prefix: str = "G",
        *,
        items: list[tuple[str, str]] | None = None,  # (uri, text)
        error: str | None = None,
        raises: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        self.name = name
        self.ref_prefix = ref_prefix
        self.display_name = f"Fake {name}"
        self.description = f"fake {name}"
        self._items = items or []
        self._error = error
        self._raises = raises
        self._delay_s = delay_s
        self.tasks: list[SourceTask] = []

    async def startup(self) -> None:
        return None

    async def health(self) -> bool:
        return self._error is None

    async def retrieve(self, task: SourceTask) -> SourceResult:
        self.tasks.append(task)
        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        if self._raises:
            raise self._raises
        if self._error:
            return SourceResult(source=self.name, error=self._error)
        items = [
            ContextItem(source=self.name, uri=uri, label=f"label {i}", text=text)
            for i, (uri, text) in enumerate(self._items, start=1)
        ]
        rows = [{"uri": uri, "text": text} for uri, text in self._items]
        return SourceResult(source=self.name, sparql="SELECT ...", items=items, rows=rows)
