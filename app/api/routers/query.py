from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.exceptions import RequestValidationError

from app.api.deps import get_pipeline, get_settings_dep
from app.api.schemas import ErrorResponse, QueryRequest, QueryResponse
from app.core.config import Settings
from app.pipeline.orchestrator import GraphRAGPipeline

router = APIRouter(prefix="/api/v1", tags=["query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        502: {"model": ErrorResponse, "description": "All sources or the LLM failed"},
        503: {"model": ErrorResponse, "description": "Pipeline not available"},
    },
)
async def query(
    body: QueryRequest,
    settings: Annotated[Settings, Depends(get_settings_dep)],
    pipeline: Annotated[GraphRAGPipeline, Depends(get_pipeline)],
) -> QueryResponse:
    """Answer a natural-language question about UU PDP with cited references."""
    question = body.query.strip()
    limit = settings.pipeline.max_query_chars
    if len(question) < 3 or len(question) > limit:
        raise RequestValidationError(
            [
                {
                    "type": "string_length",
                    "loc": ("body", "query"),
                    "msg": f"query must be 3-{limit} characters after trimming",
                    "input": body.query[:100],
                }
            ]
        )
    answer = await pipeline.run(question)
    return QueryResponse.from_answer(
        answer,
        model=settings.gemini.model_for("synthesizer"),
        include_rows=body.include_rows,
    )
