"""Wikidata knowledge source: a cached "entity card" for the law (§5.6).

No LLM text-to-SPARQL. Two fixed queries (``queries/*.rq``) fetch the item's statements and its
labels / aliases / sitelinks. The result is turned into ``ContextItem``s once and cached for
``cache_ttl_s``. When a refresh fails, the last good card is served (with a warning) and
Wikidata is not asked again for ``retry_after_s``.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import httpx

from app.core.config import WIKIDATA_ENTITY_RE, Settings
from app.core.errors import SparqlEndpointError, SparqlError
from app.pipeline.models import ContextItem, SourceResult, SourceTask
from app.sparql.client import AsyncSparqlClient
from app.sparql.results import Term, rows_to_strings

logger = logging.getLogger(__name__)

QUERIES_DIR = Path(__file__).resolve().parent / "queries"
ENTITY_PLACEHOLDER = "__ENTITY__"
WD_ENTITY = "http://www.wikidata.org/entity/"
XSD_DATETIME = "http://www.w3.org/2001/XMLSchema#dateTime"
MAX_CONCURRENT_REQUESTS = 2  # be polite to the public endpoint
_ENTITY_IRI_RE = re.compile(r"^http://www\.wikidata\.org/entity/([PQ]\d+)$")
_LABEL_KINDS = ("label", "alias", "sitelink")
CardStatus = Literal["ok", "stale", "down"]

DESCRIPTION = (
    "Wikidata metadata about the law as a document: official title, document type, "
    "jurisdiction, signatory, publication / promulgation / effective dates, links to the "
    "official text and PDF downloads (peraturan.go.id, BPK, JDIHN), Wikisource and Commons copies."
)


def load_query(name: str, entity: str) -> str:
    """Read ``queries/<name>.rq`` and substitute the entity id (validated first)."""
    if not WIKIDATA_ENTITY_RE.fullmatch(entity):
        raise ValueError(f"not a Wikidata item id: {entity!r}")
    text = (QUERIES_DIR / f"{name}.rq").read_text(encoding="utf-8")
    return text.replace(ENTITY_PLACEHOLDER, entity)


def build_wikidata_client(settings: Settings, http: httpx.AsyncClient) -> AsyncSparqlClient:
    """SPARQL client for WDQS. Requires ``WIKIDATA__USER_AGENT`` (Wikidata's policy)."""
    cfg = settings.wikidata
    if not cfg.user_agent:
        raise ValueError("WIKIDATA__USER_AGENT is not set")
    return AsyncSparqlClient(
        cfg.endpoint,
        http=http,
        headers={"User-Agent": cfg.user_agent},
        timeout_s=cfg.timeout_s,
    )


# -- card --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EntityCard:
    entity: str
    items: tuple[ContextItem, ...]
    rows: tuple[dict[str, str], ...]
    fetched_at: datetime  # wall clock, for messages
    fetched_mono: float  # monotonic clock, for the TTL


def _entity_id(iri: str) -> str | None:
    match = _ENTITY_IRI_RE.match(iri)
    return match.group(1) if match else None


def _term_text(term: Term | None, label: Term | None = None) -> str:
    """Human-readable value: item label (+ id), plain date, or the raw value."""
    if term is None:
        return ""
    if term.type == "uri":
        qid = _entity_id(term.value)
        if qid:
            name = label.value if label is not None else ""
            return f"{name} ({qid})" if name and name != qid else qid
        return term.value
    if term.datatype == XSD_DATETIME and term.value.endswith("T00:00:00Z"):
        return term.value[: -len("T00:00:00Z")]
    return term.value


def _pid_sort_key(pid: str) -> tuple[int, str]:
    return (int(pid[1:]) if pid[1:].isdigit() else 1 << 30, pid)


def build_card_items(
    entity: str,
    statement_rows: Sequence[Mapping[str, Term]],
    label_rows: Sequence[Mapping[str, Term]],
) -> list[ContextItem]:
    """Turn the two query results into context items: one per statement, plus one for
    labels / aliases / sitelinks. Raises ``ValueError`` when there are no statements."""
    entity_iri = WD_ENTITY + entity
    statements: dict[str, dict] = {}  # statement IRI -> grouped statement
    for row in statement_rows:
        prop, stmt, value = row.get("property"), row.get("statement"), row.get("value")
        if prop is None or stmt is None or value is None:
            continue
        pid = _entity_id(prop.value)
        if pid is None:
            continue
        entry = statements.setdefault(
            stmt.value,
            {
                "pid": pid,
                "property_label": (row["propertyLabel"].value if "propertyLabel" in row else pid),
                "value": value,
                "value_text": _term_text(value, row.get("valueLabel")),
                "qualifiers": {},  # qualifier pid -> (label, [values])
            },
        )
        qualifier, qvalue = row.get("qualifier"), row.get("qualifierValue")
        qpid = _entity_id(qualifier.value) if qualifier is not None else None
        if qpid and qvalue is not None:
            qlabel = row["qualifierLabel"].value if "qualifierLabel" in row else qpid
            values = entry["qualifiers"].setdefault(qpid, (qlabel, []))[1]
            text = _term_text(qvalue, row.get("qualifierValueLabel"))
            if text not in values:
                values.append(text)
    if not statements:
        raise ValueError(f"Wikidata returned no statements for {entity}")

    items: list[ContextItem] = []
    # Stable order (property id, then value) so citation ids do not move between refreshes.
    ordered = sorted(statements.values(), key=lambda s: (_pid_sort_key(s["pid"]), s["value_text"]))
    for s in ordered:
        qualifiers = sorted(s["qualifiers"].items(), key=lambda kv: _pid_sort_key(kv[0]))
        qualifier_text = "; ".join(
            f"{label}: {', '.join(sorted(values))}" for _, (label, values) in qualifiers
        )
        text = f"{s['property_label']}: {s['value_text']}"
        if qualifier_text:
            text += f" ({qualifier_text})"
        value: Term = s["value"]
        data = {
            "entity": entity,
            "property": s["pid"],
            "property_label": s["property_label"],
            "value": value.value,
        }
        for qpid, (_, values) in qualifiers:
            data[qpid] = " | ".join(sorted(values))
        items.append(
            ContextItem(
                source="wikidata",
                uri=value.value if _entity_id(value.value) else entity_iri,
                label=s["property_label"],
                text=text,
                data=data,
            )
        )

    names: dict[str, set[str]] = {}
    for row in label_rows:
        kind, value = row.get("kind"), row.get("value")
        if kind is None or value is None or kind.value not in _LABEL_KINDS:
            continue
        key = f"{kind.value} ({value.lang})" if value.lang else kind.value
        names.setdefault(key, set()).add(value.value)
    if names:
        ordered_keys = sorted(names, key=lambda k: (_LABEL_KINDS.index(k.split(" ")[0]), k))
        items.append(
            ContextItem(
                source="wikidata",
                uri=entity_iri,
                label="labels, aliases and sitelinks",
                text="; ".join(f"{k}: {' | '.join(sorted(names[k]))}" for k in ordered_keys),
                data={"entity": entity, **{k: " | ".join(sorted(names[k])) for k in ordered_keys}},
            )
        )
    return items


# -- source ------------------------------------------------------------------------------------


class WikidataSource:
    name = "wikidata"
    ref_prefix = "W"
    display_name = "Wikidata"
    description = DESCRIPTION

    def __init__(
        self,
        client: AsyncSparqlClient,
        *,
        entity: str = "Q129566676",
        cache_ttl_s: float = 21_600,
        retry_after_s: float = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.entity = entity
        self.cache_ttl_s = cache_ttl_s
        self.retry_after_s = retry_after_s
        self.statements_query = load_query("entity_statements", entity)
        self.labels_query = load_query("entity_labels", entity)
        self._clock = clock
        self._card: EntityCard | None = None
        self._last_error: str | None = None
        self._retry_at = 0.0  # monotonic time before which no refresh is attempted
        self._lock = asyncio.Lock()  # one refresh at a time (no stampede)
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    # -- lifecycle ---------------------------------------------------------------------------

    async def startup(self) -> None:
        """Fetch the card once. Raises if Wikidata cannot be reached; the card is then
        fetched lazily on the first request."""
        await self.get_card()

    async def health(self) -> bool:
        return await self.status() != "down"

    async def status(self) -> CardStatus:
        """``ok`` (fresh card), ``stale`` (refresh failed, last good card served) or ``down``."""
        try:
            _, warning = await self.get_card()
        except SparqlError:
            return "down"
        return "stale" if warning else "ok"

    # -- cache -------------------------------------------------------------------------------

    def _is_fresh(self, card: EntityCard | None) -> bool:
        return card is not None and self._clock() - card.fetched_mono < self.cache_ttl_s

    async def get_card(self) -> tuple[EntityCard, str | None]:
        """Return ``(card, warning)``. ``warning`` is set when the card is stale because the
        refresh failed. Raises ``SparqlError`` only when no card was ever fetched."""
        if self._is_fresh(self._card):
            return self._card, None  # type: ignore[return-value]
        async with self._lock:
            card = self._card
            if self._is_fresh(card):  # refreshed by the request we waited for
                return card, None  # type: ignore[return-value]
            if self._clock() < self._retry_at:  # recent failure: don't hammer Wikidata
                return self._fallback(card)
            try:
                new_card = await self._fetch_card()
            except (SparqlError, ValueError) as exc:
                self._last_error = str(exc) or type(exc).__name__
                self._retry_at = self._clock() + self.retry_after_s
                logger.warning(
                    "wikidata refresh failed%s: %s",
                    "; serving the last good card" if card else "",
                    self._last_error,
                )
                return self._fallback(card)
            self._card, self._last_error, self._retry_at = new_card, None, 0.0
            logger.info("wikidata card for %s cached: %d items", self.entity, len(new_card.items))
            return new_card, None

    def _fallback(self, card: EntityCard | None) -> tuple[EntityCard, str]:
        if card is None:
            raise SparqlEndpointError(
                f"Wikidata unavailable and no cached card yet: {self._last_error}"
            )
        age_min = (self._clock() - card.fetched_mono) / 60
        return card, (
            f"Wikidata refresh failed ({self._last_error}); serving the last good card, "
            f"fetched {card.fetched_at.isoformat(timespec='seconds')} ({age_min:.0f} min ago)"
        )

    async def _select(self, query: str) -> list[dict[str, Term]]:
        async with self._semaphore:
            return await self.client.select(query)

    async def _fetch_card(self) -> EntityCard:
        outcomes = await asyncio.gather(
            self._select(self.statements_query),
            self._select(self.labels_query),
            return_exceptions=True,
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
        statement_rows, label_rows = outcomes  # type: ignore[misc]
        items = build_card_items(self.entity, statement_rows, label_rows)
        return EntityCard(
            entity=self.entity,
            items=tuple(items),
            rows=tuple(rows_to_strings(statement_rows) + rows_to_strings(label_rows)),
            fetched_at=datetime.now(UTC),
            fetched_mono=self._clock(),
        )

    # -- retrieval ---------------------------------------------------------------------------

    async def retrieve(self, task: SourceTask) -> SourceResult:
        """Return the whole card (it is small; the synthesizer picks what is relevant)."""
        started = time.perf_counter()
        result = SourceResult(source=self.name, sparql=self.statements_query)
        try:
            card, warning = await self.get_card()
        except SparqlError as exc:
            result.error = str(exc)
        else:
            # Copies: the retriever assigns ref ids on the items it receives.
            result.items = [item.model_copy(deep=True) for item in card.items]
            result.rows = [dict(row) for row in card.rows]
            result.warning = warning
        result.elapsed_ms = round((time.perf_counter() - started) * 1000)
        return result
