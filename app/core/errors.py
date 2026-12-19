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


class InvalidSparqlError(SparqlError):
    """A query failed the local safety guard: empty, too long, unparsable, an Update, or
    (for LLM-generated queries) not a SELECT."""


class LLMError(Exception):
    """The language model call failed or returned something unusable."""


class AllSourcesFailedError(Exception):
    """Every knowledge source planned for a question failed."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        detail = "; ".join(f"{name}: {message}" for name, message in errors.items())
        super().__init__(f"all knowledge sources failed ({detail})")


class PipelineUnavailableError(Exception):
    """The question-answering pipeline was not built at startup (e.g. missing API key)."""


class UnsupportedMediaTypeError(Exception):
    """The request body has a content type the endpoint does not accept."""


class UnauthorizedError(Exception):
    """A required API key is missing or wrong."""


class InvalidEntityIdentifierError(Exception):
    """An entity or class identifier is not an absolute http(s) IRI or a known prefixed name."""


class EntityNotFoundError(Exception):
    """The knowledge graph has no triples about the requested entity."""
