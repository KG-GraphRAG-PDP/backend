# UU PDP GraphRAG API

FastAPI backend for GraphRAG question answering over Indonesian Law No. 27 of 2022 on
Personal Data Protection (UU PDP). The full design is in `BACKEND_PLAN.md`; the knowledge-graph
ontology is in `uu_ontology.ttl`.

## Stage 1: GraphDB connection layer

Stage 1 covers only the connection to the UU PDP knowledge graph in Ontotext GraphDB and a way
to check it. There is no LLM, pipeline, Wikidata or direct-SPARQL code yet.

| Path | Purpose |
|---|---|
| `app/core/config.py` | Settings from env / `.env` (`GRAPHDB__*`, `API__*`, `LOG_LEVEL`) |
| `app/core/errors.py` | `SparqlError`, `SparqlTimeoutError`, `SparqlEndpointError`, `SparqlQueryRejectedError` |
| `app/sparql/client.py` | `AsyncSparqlClient` (SPARQL 1.1 Protocol over `httpx`) |
| `app/sparql/results.py` | SPARQL JSON results → `Term` rows |
| `app/sparql/graphdb.py` | `build_graphdb_client()` and `check_graphdb()` |
| `app/queries/ontology.rq` | CONSTRUCT that extracts the `uu:` schema |
| `scripts/check_graphdb.py` | CLI connection report |

`check_graphdb()` runs four checks. Each one runs even if another fails:

1. `reachable`: `ASK { ?s ?p ?o }` (the repository answers and is not empty)
2. `triple_count`: `COUNT(*)` over all triples, explicit plus inferred
3. `uu_pdp_loaded`: `<https://example.org/uu/data/2022/27> a uu:UndangUndang`
4. `ontology_schema`: the CONSTRUCT in `app/queries/ontology.rq`, parsed with rdflib

### Setup

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -e ".[dev]"
cp .env.example .env              # then edit GRAPHDB__QUERY_ENDPOINT and credentials
```

`GRAPHDB__QUERY_ENDPOINT` must be the read endpoint `http://host:7200/repositories/<id>`.
Settings validation rejects the `/statements` endpoint. Use a GraphDB user that has only
Read rights.

### Check the connection (CLI)

```bash
python -m scripts.check_graphdb
```

The CLI prints the endpoint (without credentials) and each check with its value and time in
milliseconds. It exits with code `0` if all checks pass and `1` otherwise.

### Run the server

```bash
uvicorn app.main:app --reload
```

The app starts and logs the check result even when GraphDB is down.

- `GET /health` runs check 1 only and returns `{"status": "ok"|"degraded", "graphdb": "ok"|"down"}`.
- `GET /health/graphdb` runs all four checks and returns the full report as JSON.

### Tests

```bash
pytest                                   # unit + API tests, GraphDB mocked with respx (no network)
GRAPHDB_INTEGRATION=1 pytest -m integration   # live check against the GraphDB in .env
```

In PowerShell, set the variable first with `$env:GRAPHDB_INTEGRATION=1`, then run `pytest -m integration`.
