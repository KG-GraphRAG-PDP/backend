# UU PDP GraphRAG API

A FastAPI backend that answers questions about Indonesian **Law No. 27 of 2022 on Personal
Data Protection** (*UU PDP*) using GraphRAG: answers are retrieved from a knowledge graph of
the law, not from the model's memory.

For each question, the service:

1. **plans**: one Gemini call detects the intent and language and decides which data source
   answers which part of the question: the UU PDP knowledge graph in **Ontotext GraphDB**
   (the law's content), **Wikidata** (metadata about the law as a document), or both.
   Questions not about UU PDP are answered with a polite refusal, without retrieval;
2. **retrieves** from the chosen sources **in parallel**:
   - GraphDB: Gemini translates the sub-question into SPARQL, which runs on GraphDB. If
     GraphDB rejects it, the error goes back to Gemini for a corrected query (up to
     `PIPELINE__MAX_FIX_RETRIES` times);
   - Wikidata: a cached "entity card" of the law (no LLM call);
3. **answers**: Gemini writes the answer **only from the retrieved items**, citing each fact
   (`[G1]` for GraphDB, `[W1]` for Wikidata);
4. returns the answer, ending with a reference list grouped by data source, plus the
   SPARQL that was run and the raw rows per source.

A typical question costs 3 Gemini calls (planner, SPARQL, answer), plus one per SPARQL fix.
If one source fails, the answer is built from the other. Answers are in the language of the question
(Indonesian or English) and are legal information, not legal advice.

A second source, **Wikidata**, provides metadata about the law as a document (item
[`Q129566676`](https://www.wikidata.org/wiki/Q129566676)): signatory, publication,
promulgation and effective dates, jurisdiction, and links to the official text and PDFs. The item
id is read at startup from the law's `skos:exactMatch` link in GraphDB (`WIKIDATA__ENTITY` is
the fallback). It uses two fixed queries (no LLM). The result, an "entity card", is cached for
`WIKIDATA__CACHE_TTL_S`. If a refresh fails, the last good card is served with a warning.

The knowledge graph uses the ELI and SKOS vocabularies plus a custom `uu:` ontology
(`uu_ontology.ttl`). It models chapters, articles (*Pasal*), paragraphs (*ayat*), letters
(*huruf*), the official elucidation (*Penjelasan*), defined terms, personal-data categories,
actors and norms (rights, obligations, prohibitions, sanctions, exceptions). The full design
is in `BACKEND_PLAN.md`.

## Contents

- [Project setup](#project-setup)
- [API endpoints](#api-endpoints)
- [Testing the endpoints with curl](#testing-the-endpoints-with-curl)
- [Running the tests](#running-the-tests)
- [Project layout](#project-layout)

## Project setup

### Requirements

- Python 3.11 or newer
- Ontotext GraphDB with the UU PDP data loaded in a repository (default id: `uu-pdp`)
- A Google Gemini API key (https://aistudio.google.com/apikey). Without a key the server
  still starts, but `/api/v1/query` returns `503`.

### 1. Create a virtual environment and install

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. Configure `.env`

```bash
cp .env.example .env        # PowerShell: Copy-Item .env.example .env
```

Then edit `.env`. The settings you usually need to change:

| Variable | Default | Notes |
|---|---|---|
| `GRAPHDB__QUERY_ENDPOINT` | `http://localhost:7200/repositories/uu-pdp` | Must be the read endpoint `.../repositories/<id>`; `/statements` is rejected |
| `GRAPHDB__USERNAME` / `GRAPHDB__PASSWORD` | empty | Only if GraphDB security is on; use a read-only user |
| `WIKIDATA__USER_AGENT` | empty | **Required** for the Wikidata source: a name with contact info, e.g. `UU-PDP-GraphRAG/0.2 (contact: you@example.com)`. Empty disables the source |
| `WIKIDATA__CACHE_TTL_S` | `21600` | How long the Wikidata card stays fresh (6 hours) |
| `GEMINI__API_KEY` | empty | **Required** for `/api/v1/query` |
| `GEMINI__MODEL` | `gemini-3.5-flash-lite` | Model for planning, SPARQL generation and answers (`GEMINI__PLANNER_MODEL` etc. override it per step) |
| `GEMINI__FALLBACK_MODELS` | `[]` | Ordered JSON list of backup model IDs. See `.env.example` for the demo's model order. |
| `GEMINI__REASONING_EFFORT` | empty (model default) | `low` / `medium` / `high`; lower is faster |
| `PIPELINE__SOURCE_TIMEOUT_S` | `45` | Time limit for SPARQL generation, fixes and GraphDB together |
| `API__CORS_ORIGINS` | `["http://localhost:5173","http://localhost:3000"]` | Frontend origins allowed by CORS |
| `API__API_KEY` | empty | When set, `/api/v1/sparql` requires the header `X-API-Key: <value>` |
| `API__DIRECT_SPARQL_ENABLED` | `true` | `false` removes `/api/v1/sparql` (it then returns `404`) |
| `SPARQL__DEFAULT_LIMIT` | `1000` | `LIMIT` added to direct SELECT queries that have none |

Each Gemini step uses its configured model first. If a call hits a provider rate limit (HTTP
429), that step tries the configured backup models in order within the same time budget.
The query response's `model` field identifies the model that generated the answer.

`.env.example` lists every variable with a short explanation. `.env` is gitignored, so keep
your API key there and never commit it.

### 3. Check the GraphDB connection

```bash
python -m scripts.check_graphdb
```

This prints a report of four checks: the repository answers, its triple count, the UU PDP
law is loaded, and the ontology schema can be read. It exits with code `0` when all pass.

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

The API is then available at http://localhost:8000. Interactive documentation (Swagger UI)
is at http://localhost:8000/docs.

The server starts even when GraphDB, Wikidata or Gemini is unavailable. The startup log shows what
failed, and `/health` reports `degraded`.

## API endpoints

| Method | Path | Status | Description |
|---|---|---|---|
| `POST` | `/api/v1/query` | Available | Answers a natural-language question about UU PDP with the GraphRAG pipeline. Returns the answer, cited references, and per source the SPARQL that was run and its rows. |
| `POST` | `/api/v1/sparql` | Available | Runs a raw SPARQL query on GraphDB only (no Gemini, no Wikidata) and returns GraphDB's response unchanged. Read-only: SPARQL Update and `SERVICE` are rejected. |
| `GET` | `/health` | Available | Quick liveness check: one `ASK` query to GraphDB, plus the state of the Wikidata card. Reports `ok` or `degraded`. |
| `GET` | `/api/v1/entities` | Available | Entity explorer: paginated list of the entities in the knowledge graph, with optional label search (`q`) and class filter (`type`). Fixed queries on GraphDB only. |
| `GET` | `/api/v1/entities/detail` | Available | One entity's properties with their values (outgoing) and the entities that reference it (incoming). Fixed queries on GraphDB only. |
| `GET` | `/health/graphdb` | Available | Full GraphDB self-check (connectivity, triple count, UU PDP data loaded, ontology schema), with the value and duration of each check. |

### Errors

Errors return a JSON body with the exception name, a detail message and the request id. The
request id is also in the `X-Request-ID` response header and in the server log.

```json
{ "error": "AllSourcesFailedError", "detail": "...", "request_id": "42440ca6e8b2" }
```

| Status | When |
|---|---|
| `400` | Entity explorer: `uri` or `type` is not an absolute http(s) IRI or a prefixed name with a known prefix |
| `400` | `/api/v1/sparql`: invalid SPARQL, SPARQL Update, `SERVICE`, or GraphDB rejected or could not evaluate the query, e.g. an unknown function (GraphDB's message is in `detail`) |
| `401` | `/api/v1/sparql`: missing or wrong `X-API-Key` (only when `API__API_KEY` is set) |
| `404` | `/api/v1/entities/detail`: the knowledge graph has no triples about the entity |
| `415` | `/api/v1/sparql`: `Content-Type` is not `application/sparql-query` or `application/json` |
| `422` | `/api/v1/query`: invalid request body (for example a `query` shorter than 3 or longer than 1000 characters). Entity explorer: `limit` outside 1–200, negative `offset`, `q` over 100 characters |
| `502` | Gemini failed, every knowledge source failed, or GraphDB is unreachable / failed with a server error (`detail` says which and why) |
| `503` | The query pipeline is not available (usually `GEMINI__API_KEY` is not set) |
| `504` | `/api/v1/sparql` and the entity explorer: the query ran longer than `GRAPHDB__QUERY_TIMEOUT_S` (stopped by GraphDB, or no answer in time) |

## Testing the endpoints with curl

The examples assume the server runs on `localhost:8000` and use bash syntax (Git Bash, WSL,
Linux, macOS).

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{ "status": "ok", "graphdb": "ok", "wikidata": "ok" }
```

`status` is `degraded` when any of these holds:

- `"graphdb": "down"`: GraphDB is not reachable or the repository is empty.
- `"wikidata": "stale"`: the last refresh from Wikidata failed. The last good card is still
  served, so answers keep working. Wikidata is retried after `WIKIDATA__RETRY_AFTER_S`.
- `"wikidata": "down"`: Wikidata failed and no card has been fetched yet.
- `"wikidata": "disabled"`: `WIKIDATA__USER_AGENT` is not set.

Wikidata itself is only queried when the cached card has expired.

### `GET /health/graphdb`

```bash
curl http://localhost:8000/health/graphdb
```

```json
{
  "ok": true,
  "endpoint": "http://localhost:7200/repositories/uu-pdp",
  "checks": [
    { "name": "reachable",       "ok": true, "value": true, "elapsed_ms": 841,  "error": null, "description": "ASK { ?s ?p ?o }" },
    { "name": "triple_count",    "ok": true, "value": 6196, "elapsed_ms": 847,  "error": null, "description": "SELECT (COUNT(*) AS ?n) WHERE { ?s ?p ?o }" },
    { "name": "uu_pdp_loaded",   "ok": true, "value": true, "elapsed_ms": 663,  "error": null, "description": "ASK { <https://example.org/uu/data/2022/27> a ... }" },
    { "name": "ontology_schema", "ok": true, "value": 219,  "elapsed_ms": 1741, "error": null, "description": "CONSTRUCT app/sources/graphdb/queries/ontology.rq" }
  ],
  "elapsed_ms": 1929
}
```

A failing check has `"ok": false` and the reason in `"error"`.

### `POST /api/v1/query`

Request body:

| Field | Type | Default | Description |
|---|---|---|---|
| `query` | string, 3–1000 characters | required | The question, in Indonesian or English |
| `include_rows` | boolean | `true` | Include the raw rows of each source in `sources[].rows` |

Each entry in the response's `sources` list has an `error` (that source failed) and a
`warning` (it answered with a caveat, e.g. Wikidata served its last good card because a
refresh failed).

The `answer` ends with the cited references, grouped by data source. The same items are in
the `references` array, for clients that render them separately:

```text
UU PDP diundangkan pada tanggal 17 Oktober 2022 [G1] dan ditandatangani oleh Joko Widodo [W8].
...

**Referensi**
UU PDP knowledge graph (GraphDB):
- [G1] Undang-Undang Nomor 27 Tahun 2022 tentang Pelindungan Data Pribadi — https://example.org/uu/data/2022/27
Wikidata:
- [W8] penanda tangan — http://www.wikidata.org/entity/Q3318231
```

The heading is `Referensi` for Indonesian questions and `References` for English ones.

Question in Indonesian:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Apa saja kewajiban Prosesor Data Pribadi?"}'
```

Question in English, without the raw rows:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the specific categories of personal data?", "include_rows": false}'
```

A question for both GraphDB and Wikidata (needs `WIKIDATA__USER_AGENT`). The response has
`"intent": "mixed"` and one entry per source in `sources`:

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"query": "When did UU PDP take effect and what must a controller do after a data breach?"}'
```

### `POST /api/v1/sparql`

- **Body:** the raw query with `Content-Type: application/sparql-query`, or
  `{"query": "..."}` with `Content-Type: application/json`.
- **Response format:** SELECT and ASK return SPARQL results JSON
  (`application/sparql-results+json`). CONSTRUCT and DESCRIBE return JSON-LD
  (`application/ld+json`).
- **Response headers:** `X-Query-Form` (`SELECT`, `ASK`, `CONSTRUCT` or `DESCRIBE`) and
  `X-Elapsed-Ms` (time spent in GraphDB).
- **Limits:** a SELECT without `LIMIT` gets `LIMIT 1000` (`SPARQL__DEFAULT_LIMIT`). Queries over
  `SPARQL__MAX_QUERY_CHARS` (20,000) characters are rejected.
- **Rejected before reaching GraphDB:** SPARQL Update (`INSERT`, `DELETE`, `DROP`, `LOAD`, …)
  and `SERVICE` clauses. `SERVICE` would make GraphDB fetch any URL the caller names.

SELECT, with the query as the raw body (`--data-binary` keeps the line breaks):

```bash
curl -X POST http://localhost:8000/api/v1/sparql \
  -H "Content-Type: application/sparql-query" \
  --data-binary 'PREFIX uu: <https://example.org/uu/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?norma ?label WHERE {
  ?norma a uu:Kewajiban ; uu:applies_to uu:ProsesorDataPribadi ; rdfs:label ?label .
}'
```

```json
{
  "head" : { "vars" : [ "norma", "label" ] },
  "results" : {
    "bindings" : [
      {
        "norma" : { "type" : "uri", "value" : "https://example.org/uu/data/2022/27/norma/pasal/29/ayat/1/kewajiban" },
        "label" : { "xml:lang" : "id", "type" : "literal", "value" : "Kewajiban — Pasal 29 ayat (1)" }
      }
    ]
  }
}
```

### `GET /api/v1/entities`

| Parameter | Default | Description |
|---|---|---|
| `q` | none | Case-insensitive substring of the `rdfs:label` or `skos:prefLabel` (max 100 characters). Only labelled entities can match |
| `type` | none | Only entities of this class: an absolute IRI or a prefixed name such as `uu:Pasal`, `uu:Kewajiban`, `skos:Concept` |
| `limit` | `50` | 1–200 |
| `offset` | `0` | For paging |

An entity is any IRI under `https://example.org/uu/` that has a type, except properties.
Ontology classes are included. Labelled entities come first, sorted by label; the unlabelled
ones (Penjelasan, Konsideran and Mengingat nodes) come last. `types` lists only the types
stated in the data. Known prefixes: `uu`, `doc` (`https://example.org/uu/data/2022/27/`),
`rdf`, `rdfs`, `owl`, `skos`, `eli`, `xsd`.

```bash
curl "http://localhost:8000/api/v1/entities?q=pengendali"
```

```json
{
  "total": 2, "limit": 50, "offset": 0,
  "items": [
    { "uri": "https://example.org/uu/data/2022/27/konsep/pengendali-data-pribadi",
      "label": "Pengendali Data Pribadi",
      "types": ["http://www.w3.org/2004/02/skos/core#Concept"] },
    { "uri": "https://example.org/uu/ontology#PengendaliDataPribadi",
      "label": "Pengendali Data Pribadi",
      "types": ["https://example.org/uu/ontology#Aktor", "https://example.org/uu/ontology#Peran"] }
  ]
}
```

More examples:

```bash
curl "http://localhost:8000/api/v1/entities"                                   # all 676, first page
curl "http://localhost:8000/api/v1/entities?type=uu:Kewajiban&limit=20&offset=20"
```

### `GET /api/v1/entities/detail`

| Parameter | Default | Description |
|---|---|---|
| `uri` | required | The entity: an absolute IRI (URL-encoded) or a prefixed name such as `doc:pasal/46/ayat/1` |
| `inferred` | `false` | `true` also returns triples derived by GraphDB's reasoning |

The IRI is a query parameter, not part of the path, because entity IRIs contain `/` and `#`.
Encode it (`encodeURIComponent` in JavaScript); an unencoded `#` never reaches the server.

```bash
curl "http://localhost:8000/api/v1/entities/detail?uri=https%3A%2F%2Fexample.org%2Fuu%2Fdata%2F2022%2F27%2Fpasal%2F46%2Fayat%2F1"
```

The response has the entity's `label` and `types`, then:

- `properties`: its outgoing triples grouped by property. Each value has its `type` (`uri`,
  `literal` or `bnode`), `value`, `lang` or `datatype`, and for IRIs a `label`. Unlabelled
  properties and values get a prefixed name instead, such as `rdf:type`.
- `referenced_by`: the entities that point to it, grouped by property (at most 500;
  `referenced_by_truncated` is `true` when there are more).

```json
{
  "uri": "https://example.org/uu/data/2022/27/pasal/46/ayat/1",
  "label": "ayat (1)",
  "types": [{ "uri": "https://example.org/uu/ontology#Ayat", "label": "Ayat" }],
  "inferred": false,
  "properties": [
    { "property": "https://example.org/uu/ontology#has_part", "property_label": "memiliki bagian",
      "values": [
        { "type": "uri", "value": "https://example.org/uu/data/2022/27/pasal/46/ayat/1/huruf/a", "lang": null, "datatype": null, "label": "huruf a" },
        { "type": "uri", "value": "https://example.org/uu/data/2022/27/pasal/46/ayat/1/huruf/b", "lang": null, "datatype": null, "label": "huruf b" }
      ] }
  ],
  "referenced_by": [
    { "property": "https://example.org/uu/ontology#refers_to", "property_label": "merujuk ke",
      "subjects": [
        { "uri": "https://example.org/uu/data/2022/27/pasal/46/ayat/2", "label": "ayat (2)" },
        { "uri": "https://example.org/uu/data/2022/27/pasal/57/ayat/1", "label": "ayat (1)" }
      ] }
  ],
  "referenced_by_truncated": false
}
```

(Shortened: the real response has every property, e.g. `rdf:type`, `uu:teks`, `uu:is_part_of`.)

`requests/query.http` has these and the other endpoints' requests ready to run in VS Code
(REST Client) or JetBrains IDEs.

## Running the tests

```bash
pytest                                       # unit and API tests; no network, GraphDB and Gemini are mocked
GRAPHDB_INTEGRATION=1 pytest -m integration  # live tests against the GraphDB (and Gemini) in .env
WIKIDATA_INTEGRATION=1 pytest -m integration tests/integration/test_wikidata_live.py  # live Wikidata
```

In PowerShell: `$env:GRAPHDB_INTEGRATION=1; pytest -m integration`.

The Wikidata unit tests use real Wikidata responses recorded in `tests/sources/fixtures/`.

The integration tests check the GraphDB connection and run every few-shot example query
against the real data. When `GEMINI__API_KEY` is set, they also send three end-to-end
questions through `/api/v1/query` (plus a mixed GraphDB + Wikidata question when
`WIKIDATA__USER_AGENT` is set, and an out-of-scope one), which uses a few Gemini calls each.

## Project layout

```
app/
├── main.py                 # create_app(): startup, CORS, routers, error handlers
├── api/                    # HTTP layer: routes, schemas, error mapping, request-id middleware
├── core/                   # settings, domain exceptions, logging
├── pipeline/               # planner -> retriever -> synthesizer -> orchestrator
├── sources/
│   ├── base.py             # KnowledgeSource protocol and registry
│   ├── graphdb/
│   │   ├── connection.py   # GraphDB client setup and the four connection checks
│   │   ├── source.py       # text-to-SPARQL, fix loop, rows -> context items
│   │   ├── prompts.py      # SPARQL generation and fix prompts
│   │   ├── explorer.py     # entity list / detail (fixed queries, no LLM)
│   │   ├── explorer_queries.py  # fills the explorer templates; input validation
│   │   └── queries/        # ontology.rq (schema for the LLM), explorer templates
│   └── wikidata/
│       ├── source.py       # entity card: fixed queries, cache, last-good-card fallback
│       └── queries/        # entity_statements.rq, entity_labels.rq
├── llm/                    # Gemini model construction, synthesizer prompt
└── sparql/                 # generic SPARQL client, safety guard, result parsing
scripts/check_graphdb.py    # CLI connection check
requests/query.http         # saved manual-test requests
tests/                      # mirrors app/; tests/integration needs the live services
```

Dependencies point one way: `api` → `pipeline` → `sources` → `sparql`, with `llm` used by
`pipeline` and `sources`. Only `app/api/` and `app/main.py` import FastAPI.
