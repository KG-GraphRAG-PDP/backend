"""Knowledge-source contract and registry."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from app.pipeline.models import SourceResult, SourceTask


@runtime_checkable
class KnowledgeSource(Protocol):
    name: str  # "graphdb" | "wikidata"
    ref_prefix: str  # "G" | "W" -> citation ids G1, G2, W1 ...
    display_name: str  # shown to users in the answer's reference list
    description: str  # one paragraph, injected into the planner prompt

    async def startup(self) -> None: ...

    async def health(self) -> bool: ...

    async def retrieve(self, task: SourceTask) -> SourceResult:
        """Answer one sub-question. Normal failures are returned as ``SourceResult(error=...)``."""
        ...


class SourceRegistry:
    def __init__(self) -> None:
        self._sources: dict[str, KnowledgeSource] = {}

    def register(self, source: KnowledgeSource) -> None:
        if source.name in self._sources:
            raise ValueError(f"source {source.name!r} is already registered")
        if any(s.ref_prefix == source.ref_prefix for s in self._sources.values()):
            raise ValueError(f"ref_prefix {source.ref_prefix!r} is already in use")
        self._sources[source.name] = source

    def get(self, name: str) -> KnowledgeSource:
        try:
            return self._sources[name]
        except KeyError:
            raise KeyError(f"unknown source {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._sources

    def names(self) -> list[str]:
        return list(self._sources)

    def display_name(self, name: str) -> str:
        source = self._sources.get(name)
        return getattr(source, "display_name", None) or name

    def descriptions(self) -> str:
        return "\n".join(f"- {s.name}: {s.description}" for s in self._sources.values())
