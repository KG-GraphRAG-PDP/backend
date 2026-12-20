"""Application settings (pydantic-settings), grouped per area.

Environment variables use ``__`` as the nested delimiter, e.g.
``GRAPHDB__QUERY_ENDPOINT`` -> ``settings.graphdb.query_endpoint``.
Groups: GraphDB, Wikidata, Gemini, pipeline, direct SPARQL, API (§7).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# http(s)://host[:port]/optional/prefix/repositories/<id>  (optional trailing slash)
_REPOSITORY_ENDPOINT_RE = re.compile(r"^https?://[^\s/]+(?:/[^\s]*)?/repositories/[^/\s]+/?$")


class GraphDBSettings(BaseModel):
    query_endpoint: str = "http://localhost:7200/repositories/uu-pdp"
    username: str | None = None
    password: SecretStr | None = None
    query_timeout_s: int = Field(default=30, gt=0)
    max_result_rows: int = Field(default=100, gt=0)

    @field_validator("query_endpoint")
    @classmethod
    def _validate_query_endpoint(cls, value: str) -> str:
        value = value.strip()
        if value.rstrip("/").endswith("/statements"):
            raise ValueError(
                "GRAPHDB__QUERY_ENDPOINT must be the read endpoint "
                "(.../repositories/<id>), not the /statements update endpoint"
            )
        if not _REPOSITORY_ENDPOINT_RE.match(value):
            raise ValueError(
                "GRAPHDB__QUERY_ENDPOINT must look like http(s)://host:port/repositories/<id>"
            )
        return value.rstrip("/")

    @field_validator("username")
    @classmethod
    def _blank_username_is_none(cls, value: str | None) -> str | None:
        return value or None


WIKIDATA_ENTITY_RE = re.compile(r"Q\d+")  # use with fullmatch()


class WikidataSettings(BaseModel):
    endpoint: str = "https://query.wikidata.org/sparql"
    entity: str = "Q129566676"
    # Wikidata asks every client for a descriptive User-Agent with contact info, e.g.
    # "UU-PDP-GraphRAG/0.2 (contact: you@example.com)". Unset -> the Wikidata source is disabled.
    user_agent: str | None = None
    timeout_s: float = Field(default=20, gt=0)
    # How long a fetched entity card counts as fresh.
    cache_ttl_s: float = Field(default=21_600, ge=0)
    # After a failed refresh, wait this long before asking Wikidata again. Meanwhile the
    # last good card is served (or the source reports itself down if there is none).
    retry_after_s: float = Field(default=60, ge=0)

    @field_validator("endpoint")
    @classmethod
    def _validate_endpoint(cls, value: str) -> str:
        value = value.strip()
        if not re.match(r"^https?://[^\s/]+(?:/\S*)?$", value):
            raise ValueError("WIKIDATA__ENDPOINT must be an http(s) URL")
        return value

    @field_validator("entity")
    @classmethod
    def _validate_entity(cls, value: str) -> str:
        value = value.strip()
        if not WIKIDATA_ENTITY_RE.fullmatch(value):
            raise ValueError("WIKIDATA__ENTITY must be a Wikidata item id such as Q129566676")
        return value

    @field_validator("user_agent", mode="before")
    @classmethod
    def _blank_user_agent_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value


LLMRole = Literal["planner", "sparql", "synthesizer"]
ReasoningEffort = Literal["minimal", "low", "medium", "high", "xhigh"]


class GeminiSettings(BaseModel):
    # Optional at load time so the app (health, GraphDB checks) still starts without a key;
    # the query pipeline is disabled and /api/v1/query answers 503 until it is set.
    api_key: SecretStr | None = None
    model: str | None = None
    planner_model: str | None = None
    sparql_model: str | None = None
    synthesizer_model: str | None = None
    fallback_models: list[str] = Field(default_factory=list)
    temperature: float | None = Field(default=None, ge=0, le=2)
    # Gemini "thinking" depth. None = the model's default. Lower is faster; not every model
    # supports every level (gemini-3.8-flash rejects "minimal").
    reasoning_effort: ReasoningEffort | None = None
    # Per HTTP attempt. The pipeline additionally caps every call by its own time budget.
    timeout_s: float = Field(default=60, gt=0)
    max_retries: int = Field(default=2, ge=0)

    @field_validator(
        "api_key",
        "planner_model",
        "sparql_model",
        "synthesizer_model",
        "temperature",
        "reasoning_effort",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        # "GEMINI__TEMPERATURE=" in .env means "unset", not an invalid float.
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def model_for(self, role: LLMRole) -> str | None:
        override = {
            "planner": self.planner_model,
            "sparql": self.sparql_model,
            "synthesizer": self.synthesizer_model,
        }[role]
        return override or self.model


class PipelineSettings(BaseModel):
    max_fix_retries: int = Field(default=3, ge=0)
    source_timeout_s: float = Field(default=45, gt=0)
    max_query_chars: int = Field(default=1000, ge=3)


class SparqlSettings(BaseModel):
    """Limits for the direct SPARQL endpoint (POST /api/v1/sparql)."""

    max_query_chars: int = Field(default=20_000, gt=0)
    default_limit: int = Field(default=1000, gt=0)  # appended to SELECT queries without LIMIT


class ApiSettings(BaseModel):
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    # When set, POST /api/v1/sparql requires the header "X-API-Key: <value>".
    api_key: SecretStr | None = None
    direct_sparql_enabled: bool = True

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    log_level: str = "INFO"
    graphdb: GraphDBSettings = GraphDBSettings()
    wikidata: WikidataSettings = WikidataSettings()
    gemini: GeminiSettings = GeminiSettings()
    pipeline: PipelineSettings = PipelineSettings()
    sparql: SparqlSettings = SparqlSettings()
    api: ApiSettings = ApiSettings()


@lru_cache
def get_settings() -> Settings:
    return Settings()
