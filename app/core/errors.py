"""Domain exceptions. No HTTP status codes here; the api layer maps them."""

from __future__ import annotations


class SparqlError(Exception):
    """Base class for failures talking to a SPARQL endpoint."""


class SparqlTimeoutError(SparqlError):
    """The endpoint did not answer within the configured timeout."""


class SparqlEndpointError(SparqlError):
    """The endpoint is unreachable, failed server-side (5xx), or sent an unusable response."""


class SparqlQueryRejectedError(SparqlError):
    """The endpoint rejected the query (4xx), e.g. a syntax error or a missing repository.

    ``status_code`` is the status the *endpoint* returned, kept for diagnostics.
    """

    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        super().__init__(
            f"SPARQL endpoint rejected the query ({status_code}): {body.strip()[:500]}"
        )
