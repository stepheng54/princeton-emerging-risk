"""Provenance log: URL, access date, vintage, and SHA-256 for every raw file.

Stored in docs/provenance.json (committed; contains no records, only metadata). Run
`scripts/01_acquire_data.py` to refresh it; copy the summary table into docs/data-notes.md.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from emerging_risk import paths
from emerging_risk.config import file_sha256


def load() -> dict[str, Any]:
    if paths.PROVENANCE.exists():
        return json.loads(paths.PROVENANCE.read_text(encoding="utf-8"))
    return {}


def record(
    key: str,
    file: Path,
    source: str,
    vintage: str | None = None,
    terms: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Add or replace one entry, keyed by a stable name (e.g. 'roads', 'crashes_2014')."""
    entries = load()
    entry = {
        "file": str(Path(file).resolve().relative_to(paths.ROOT)).replace("\\", "/"),
        "source": source,
        "accessed": date.today().isoformat(),
        "vintage": vintage,
        "sha256": file_sha256(file),
        "bytes": Path(file).stat().st_size,
        "terms": terms,
        **extra,
    }
    entries[key] = entry
    paths.PROVENANCE.parent.mkdir(parents=True, exist_ok=True)
    paths.PROVENANCE.write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
    return entry


def markdown_table() -> str:
    rows = ["| Key | Source | Accessed | Vintage | File | SHA-256 (first 12) | Terms |", "|---|---|---|---|---|---|---|"]
    for key, e in sorted(load().items()):
        rows.append(
            f"| {key} | {e['source']} | {e['accessed']} | {e.get('vintage') or ''} | "
            f"`{e['file']}` | `{e['sha256'][:12]}` | {e.get('terms') or ''} |"
        )
    return "\n".join(rows)
