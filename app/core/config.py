"""Application settings (pydantic-settings), grouped per area.

Environment variables use ``__`` as the nested delimiter, e.g.
``GRAPHDB__QUERY_ENDPOINT`` -> ``settings.graphdb.query_endpoint``.
Stage 1 only defines the GraphDB and API groups; other groups (§7) come later.
"""

from __future__ import annotations

import re
from functools import lru_cache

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


class ApiSettings(BaseModel):
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    log_level: str = "INFO"
    graphdb: GraphDBSettings = GraphDBSettings()
    api: ApiSettings = ApiSettings()


@lru_cache
def get_settings() -> Settings:
    return Settings()
