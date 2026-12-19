"""Check the GraphDB connection configured in .env / the environment.

Usage (from the project root):
    python -m scripts.check_graphdb

Exit code 0 if every check passes, 1 otherwise.
"""

from __future__ import annotations

import asyncio
import sys

import httpx
from pydantic import ValidationError

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.sources.graphdb.connection import (
    GraphDBStatus,
    build_graphdb_client,
    check_graphdb,
    load_ontology_query,
)


def format_report(status: GraphDBStatus, settings: Settings) -> str:
    cfg = settings.graphdb
    lines = [
        "GraphDB connection check",
        f"  endpoint : {status.endpoint}",
        f"  auth     : {'basic (user ' + cfg.username + ')' if cfg.username else 'none'}",
        f"  timeout  : {cfg.query_timeout_s}s (GraphDB), {cfg.query_timeout_s + 5}s (HTTP)",
        "",
    ]
    width = max(len(check.name) for check in status.checks)
    for check in status.checks:
        mark = "PASS" if check.ok else "FAIL"
        value = "-" if check.value is None else check.value
        lines.append(
            f"  [{mark}] {check.name:<{width}}  value={value!s:<10} {check.elapsed_ms:>6} ms"
        )
        lines.append(f"         {check.description.splitlines()[0]}")
        if check.error:
            lines.append(f"         error: {check.error}")
    passed = sum(check.ok for check in status.checks)
    lines += [
        "",
        f"Result: {'OK' if status.ok else 'FAILED'} "
        f"({passed}/{len(status.checks)} checks passed, {status.elapsed_ms} ms)",
    ]
    return "\n".join(lines)


async def run(settings: Settings) -> GraphDBStatus:
    async with httpx.AsyncClient() as http:
        client = build_graphdb_client(settings, http)
        return await check_graphdb(client, load_ontology_query())


def main() -> int:
    try:
        settings = get_settings()
    except ValidationError as exc:
        print(f"Invalid configuration:\n{exc}", file=sys.stderr)
        return 1
    configure_logging("WARNING")
    status = asyncio.run(run(settings))
    print(format_report(status, settings))
    return 0 if status.ok else 1


if __name__ == "__main__":
    sys.exit(main())
