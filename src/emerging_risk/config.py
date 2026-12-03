"""Load the YAML config, fix random seeds, and log each run (config + data hashes + metrics)."""

from __future__ import annotations

import hashlib
import json
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from emerging_risk import paths


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else paths.CONFIGS / "default.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def log_run(stage: str, cfg: dict[str, Any], metrics: dict[str, Any], inputs: list[Path]) -> Path:
    """Write outputs/runs/<timestamp>_<stage>.json with config, input hashes, and metrics."""
    paths.RUNS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    record = {
        "stage": stage,
        "utc": stamp,
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "inputs": {str(p.relative_to(paths.ROOT)): file_sha256(p) for p in inputs if p.exists()},
        "metrics": metrics,
    }
    out = paths.RUNS / f"{stamp}_{stage}.json"
    out.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    return out
