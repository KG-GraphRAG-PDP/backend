"""Domain exception -> HTTP response mapping (§9)."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import (
    AllSourcesFailedError,
    EntityNotFoundError,
    InvalidEntityIdentifierError,
    InvalidSparqlError,
    LLMError,
    PipelineUnavailableError,
    SparqlEndpointError,
    SparqlQueryRejectedError,
    SparqlTimeoutError,
    UnauthorizedError,
    UnsupportedMediaTypeError,
)
from app.core.logging import request_id_var

logger = logging.getLogger(__name__)

STATUS_BY_ERROR: dict[type[Exception], int] = {
    UnauthorizedError: 401,
    UnsupportedMediaTypeError: 415,
    InvalidSparqlError: 400,
    InvalidEntityIdentifierError: 400,
    EntityNotFoundError: 404,
    SparqlQueryRejectedError: 400,
    SparqlTimeoutError: 504,
    SparqlEndpointError: 502,
    AllSourcesFailedError: 502,
    LLMError: 502,
    PipelineUnavailableError: 503,
}


def error_body(exc: Exception, detail: str | None = None) -> dict[str, str]:
    return {
        "error": type(exc).__name__,
        "detail": detail if detail is not None else str(exc),
        "request_id": request_id_var.get(),
    }


async def _handle(request: Request, exc: Exception) -> JSONResponse:
    status = next((code for cls, code in STATUS_BY_ERROR.items() if isinstance(exc, cls)), 500)
    detail = exc.body if isinstance(exc, SparqlQueryRejectedError) else str(exc)
    logger.warning(
        "%s %s -> %d %s: %s", request.method, request.url.path, status, type(exc).__name__, exc
    )
    return JSONResponse(status_code=status, content=error_body(exc, detail))


def register_error_handlers(app: FastAPI) -> None:
    for exc_type in STATUS_BY_ERROR:
        app.add_exception_handler(exc_type, _handle)
