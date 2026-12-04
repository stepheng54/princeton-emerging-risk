"""Spatial split (CLAUDE.md §6).

* Every segment gets the municipality containing its midpoint (deterministic boundary rule).
* Princeton (by polygon) is the test region. Segments within `buffer_hops` line-graph hops of
  Princeton are the buffer: dropped from training so message passing / neighbor features cannot
  carry Princeton information into training nodes.
* Backtest folds: leave-one-municipality-out over the non-Princeton municipalities, each with its own
  buffer, so every non-Princeton segment is scored by a model that never saw its municipality.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from emerging_risk.graph.build import k_hop

TEST, BUFFER, TRAIN, OUTSIDE = "test", "buffer", "train", "outside"


def assign_municipality(segments: gpd.GeoDataFrame, munis: gpd.GeoDataFrame) -> pd.Series:
    mid = gpd.GeoDataFrame(
        {"seg_id": segments["seg_id"].to_numpy()},
        geometry=shapely.line_interpolate_point(segments.geometry.values, 0.5, normalized=True),
        crs=segments.crs,
    )
    j = gpd.sjoin(mid, munis[["muni", "geometry"]], how="left", predicate="within")
    j = j.drop_duplicates("seg_id").set_index("seg_id")["muni"]
    return j.reindex(segments["seg_id"]).fillna(OUTSIDE).astype(str).reset_index(drop=True)


def assign_region(muni: pd.Series, edges: pd.DataFrame, test_muni: str, buffer_hops: int) -> pd.Series:
    n = len(muni)
    is_test = (muni == test_muni).to_numpy()
    near = k_hop(edges, np.flatnonzero(is_test), buffer_hops, n) if buffer_hops > 0 else is_test
    region = np.where(is_test, TEST, np.where(near, BUFFER, TRAIN))
    region = np.where(muni.to_numpy() == OUTSIDE, OUTSIDE, region)
    return pd.Series(region, name="region")


def backtest_folds(muni: pd.Series, region: pd.Series) -> list[str]:
    """One fold per non-test municipality that has training segments."""
    return sorted(muni[region == TRAIN].unique().tolist())


def fold_masks(muni: pd.Series, region: pd.Series, edges: pd.DataFrame, held_out: str, buffer_hops: int) -> tuple[np.ndarray, np.ndarray]:
    """(train_mask, eval_mask) for one backtest fold. Eval = held-out municipality's segments
    (including any of its segments in Princeton's buffer: they are scored, never trained on)."""
    n = len(muni)
    held = (muni == held_out).to_numpy()
    near = k_hop(edges, np.flatnonzero(held), buffer_hops, n) if buffer_hops > 0 else held
    train = (region == TRAIN).to_numpy() & ~near
    return train, held


def inner_validation(muni: pd.Series, train_mask: np.ndarray, n_val: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split training rows into fit/validation by municipality (used only for early stopping)."""
    munis = sorted(muni[train_mask].unique())
    if len(munis) <= n_val:
        raise ValueError("not enough training municipalities for an inner validation split")
    rng = np.random.default_rng(seed)
    val_munis = set(rng.choice(munis, size=n_val, replace=False))
    val = train_mask & muni.isin(val_munis).to_numpy()
    return train_mask & ~val, val
