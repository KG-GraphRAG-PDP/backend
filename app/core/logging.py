"""Logging setup with a per-request id carried in a contextvar.

The id is set by the ASGI middleware in ``app/api/middleware.py`` and appears in every log
line as ``[rid]`` (``-`` outside a request).
"""

from __future__ import annotations

import logging
import os
from contextvars import ContextVar

_FORMAT = "%(asctime)s %(levelname)-8s [%(request_id)s] %(name)s: %(message)s"

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str | None = None) -> None:
    """Configure the root logger. ``level`` falls back to env ``LOG_LEVEL``, then INFO."""
    name = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    resolved = logging.getLevelName(name)
    if not isinstance(resolved, int):
        resolved = logging.INFO
    logging.basicConfig(level=resolved, format=_FORMAT, force=True)
    for handler in logging.getLogger().handlers:
        handler.addFilter(_RequestIdFilter())
    # httpx logs every request URL at INFO; keep it quiet unless debugging.
    logging.getLogger("httpx").setLevel(max(resolved, logging.WARNING))
