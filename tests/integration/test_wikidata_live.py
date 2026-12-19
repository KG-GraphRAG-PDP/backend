"""Live check against the real Wikidata Query Service.

Run with:  WIKIDATA_INTEGRATION=1 pytest -m integration tests/integration/test_wikidata_live.py
Needs WIKIDATA__USER_AGENT (in .env or the environment).
"""

from __future__ import annotations

import os

import httpx
import pytest

from app.core.config import get_settings
from app.pipeline.models import SourceTask
from app.sources.wikidata import WikidataSource, build_wikidata_client

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("WIKIDATA_INTEGRATION") != "1",
        reason="set WIKIDATA_INTEGRATION=1 to run against the real Wikidata",
    ),
]


async def test_live_wikidata_card():
    settings = get_settings()
    if not settings.wikidata.user_agent:
        pytest.skip("WIKIDATA__USER_AGENT is not set")
    async with httpx.AsyncClient() as http:
        source = WikidataSource(
            build_wikidata_client(settings, http), entity=settings.wikidata.entity
        )
        result = await source.retrieve(SourceTask(source="wikidata", sub_question="metadata"))

    assert result.error is None, result.error
    assert result.warning is None
    properties = {item.data.get("property") for item in result.items}
    # instance of, jurisdiction, publication / effective / promulgation date, signatory, URL
    assert {"P31", "P1001", "P577", "P7588", "P7589", "P1891", "P953"} <= properties
    signatory = next(i for i in result.items if i.data.get("property") == "P1891")
    assert "Q3318231" in signatory.text  # Joko Widodo
