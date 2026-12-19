"""Async SPARQL 1.1 Protocol client over a shared ``httpx.AsyncClient``."""

from __future__ import annotations

import json
import logging
import time
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.core.errors import SparqlEndpointError, SparqlQueryRejectedError, SparqlTimeoutError
from app.sparql.results import Term, parse_ask_json, parse_select_json

logger = logging.getLogger(__name__)

SPARQL_JSON = "application/sparql-results+json"
TURTLE = "text/turtle"


def redact_url(url: str) -> str:
    """Drop any ``user:password@`` part so the URL is safe to log or display."""
    parts = urlsplit(url)
    if parts.username is None and parts.password is None:
        return url
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, parts.query, parts.fragment))


class AsyncSparqlClient:
    def __init__(
        self,
        endpoint: str,
        *,
        http: httpx.AsyncClient,
        auth: tuple[str, str] | None = None,
        headers: dict[str, str] | None = None,
        timeout_s: float = 30.0,
        extra_params: dict[str, str] | None = None,
        query_error_prefixes: tuple[str, ...] = (),
        timeout_prefixes: tuple[str, ...] = (),
    ) -> None:
        """``query_error_prefixes`` / ``timeout_prefixes``: body prefixes by which this endpoint
        marks a 5xx response as the query's fault or as its own query timeout. Such responses
        raise ``SparqlQueryRejectedError`` / ``SparqlTimeoutError`` instead of
        ``SparqlEndpointError``."""
        self.endpoint = endpoint
        self._http = http
        self._auth = httpx.BasicAuth(*auth) if auth else None
        self._headers = dict(headers or {})
        self._timeout_s = timeout_s
        self._extra_params = dict(extra_params or {})
        self._query_error_prefixes = query_error_prefixes
        self._timeout_prefixes = timeout_prefixes

    @property
    def display_endpoint(self) -> str:
        """Endpoint URL without credentials."""
        return redact_url(self.endpoint)

    async def raw(
        self, query: str, accept: str, *, params: dict[str, str] | None = None
    ) -> httpx.Response:
        """POST the query as form data and return the response without checking its status.

        ``params`` are sent along with the query and override the client's ``extra_params``.
        Transport problems are still mapped: timeout -> ``SparqlTimeoutError``,
        any other transport failure -> ``SparqlEndpointError``.
        """
        data = {"query": query, **self._extra_params, **(params or {})}
        headers = {**self._headers, "Accept": accept}
        started = time.perf_counter()
        try:
            response = await self._http.post(
                self.endpoint,
                data=data,
                headers=headers,
                auth=self._auth if self._auth is not None else httpx.USE_CLIENT_DEFAULT,
                timeout=self._timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise SparqlTimeoutError(
                f"SPARQL endpoint {self.display_endpoint} timed out after {self._timeout_s:g}s"
            ) from exc
        except httpx.HTTPError as exc:  # connect errors, protocol errors, ...
            reason = str(exc) or type(exc).__name__
            raise SparqlEndpointError(
                f"SPARQL endpoint {self.display_endpoint} is unreachable: {reason}"
            ) from exc
        logger.debug(
            "SPARQL %s -> %s in %.0f ms",
            accept,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    async def select(self, query: str, *, infer: bool | None = None) -> list[dict[str, Term]]:
        """Run a SELECT. ``infer`` overrides the endpoint's default ``infer`` parameter for this
        call (GraphDB: ``False`` = only explicitly stated triples); ``None`` keeps the default."""
        params = None if infer is None else {"infer": "true" if infer else "false"}
        payload = await self._json(query, params=params)
        try:
            return parse_select_json(payload)
        except ValueError as exc:
            raise SparqlEndpointError(f"unexpected SELECT response: {exc}") from exc

    async def ask(self, query: str = "ASK { ?s ?p ?o }") -> bool:
        payload = await self._json(query)
        try:
            return parse_ask_json(payload)
        except ValueError as exc:
            raise SparqlEndpointError(f"unexpected ASK response: {exc}") from exc

    async def construct_turtle(self, query: str) -> str:
        response = await self.raw(query, TURTLE)
        self.raise_for_status(response)
        return response.text

    async def _json(self, query: str, *, params: dict[str, str] | None = None) -> dict:
        response = await self.raw(query, SPARQL_JSON, params=params)
        self.raise_for_status(response)
        try:
            return response.json()
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise SparqlEndpointError(
                f"SPARQL endpoint {self.display_endpoint} returned invalid JSON"
            ) from exc

    def raise_for_status(self, response: httpx.Response) -> None:
        """Map an error response to a domain exception.

        4xx, or 5xx whose body starts with a query-error prefix -> SparqlQueryRejectedError
        (the query is at fault); 5xx with a timeout prefix -> SparqlTimeoutError;
        any other 5xx -> SparqlEndpointError.
        """
        status = response.status_code
        if status < 400:
            return
        text = response.text.strip()
        if status >= 500:
            # str.startswith(()) is False, so an endpoint without prefixes keeps plain 5xx mapping.
            if text.startswith(self._timeout_prefixes):
                raise SparqlTimeoutError(
                    f"SPARQL endpoint {self.display_endpoint} stopped the query: {text[:500]}"
                )
            if not text.startswith(self._query_error_prefixes):
                raise SparqlEndpointError(
                    f"SPARQL endpoint {self.display_endpoint} failed ({status}): {text[:500]}"
                )
        raise SparqlQueryRejectedError(status, response.text)
