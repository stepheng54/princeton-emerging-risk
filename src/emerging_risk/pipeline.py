"""Shared helpers for the stage scripts: argument parsing and loading cached stage outputs."""

from __future__ import annotations

import argparse
import json

import geopandas as gpd
import pandas as pd

from emerging_risk import paths
from emerging_risk.config import load_config, set_seed
from emerging_risk.eval.backtest import Inputs


def args_and_config(description: str, extra=None):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None, help="YAML config (default configs/default.yaml)")
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--variant", default=None, help="label variant from config `variants` (default: config label_variant)")
    if extra:
        extra(ap)
    a = ap.parse_args()
    cfg = load_config(a.config)
    variant = a.variant or cfg.get("label_variant", "B")
    if variant not in cfg.get("variants", {"B": {}}):
        raise SystemExit(f"unknown variant {variant!r}; known: {list(cfg.get('variants', {}))}")
    cfg["label_variant"] = variant
    paths.set_variant(variant)
    set_seed(cfg["seed"])
    paths.ensure_dirs()
    if variant != "B":
        print(f"[variant {variant}] outputs -> {paths.TABLES.relative_to(paths.ROOT)}, {paths.PROCESSED.relative_to(paths.ROOT)}")
    return a, cfg


def require(*files) -> None:
    missing = [str(f.relative_to(paths.ROOT)) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"Missing inputs {missing}. Run the earlier pipeline stages first.")


def load_segments() -> gpd.GeoDataFrame:
    require(paths.SEGMENTS)
    seg = gpd.read_file(paths.SEGMENTS)
    seg = seg.sort_values("seg_id").reset_index(drop=True)
    assert (seg["seg_id"].to_numpy() == range(len(seg))).all(), "seg_id must equal row position"
    return seg


def load_inputs() -> Inputs:
    require(paths.SEGMENTS, paths.ADJACENCY, paths.FEATURES, paths.LABELS, paths.SPLITS)
    seg = load_segments()
    splits = pd.read_parquet(paths.SPLITS).sort_values("seg_id").reset_index(drop=True)
    return Inputs(
        segments=seg,
        edges=pd.read_parquet(paths.ADJACENCY),
        features=pd.read_parquet(paths.FEATURES).sort_values("seg_id").reset_index(drop=True),
        labels=pd.read_parquet(paths.LABELS).sort_values("seg_id").reset_index(drop=True),
        muni=splits["muni"],
        region=splits["region"],
        labeled=splits["labeled"].to_numpy() if "labeled" in splits else None,
    )


def write_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
