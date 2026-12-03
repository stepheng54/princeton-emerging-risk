"""Synthetic fixtures: a small grid road network with municipalities, so tests run without real data."""

from __future__ import annotations

import copy

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from emerging_risk.config import load_config
from emerging_risk.eval.backtest import Inputs
from emerging_risk.features import segment as segfeat
from emerging_risk.graph import build
from emerging_risk.splits import labels, spatial

CRS = "EPSG:3424"
FT_PER_MI = 5280.0


def grid_routes(n: int = 6, spacing: float = 1000.0) -> gpd.GeoDataFrame:
    """n horizontal + n vertical routes, vertices at every crossing (i.e. at-grade intersections)."""
    rows = []
    L = (n - 1) * spacing
    for i in range(n):
        y = i * spacing
        rows.append((f"H{i:03d}0000__", LineString([(x * spacing, y) for x in range(n)]), 0.0, L / FT_PER_MI, 7))
        x = i * spacing
        rows.append((f"V{i:03d}0000__", LineString([(x, y_ * spacing) for y_ in range(n)]), 0.0, L / FT_PER_MI, 7))
    df = pd.DataFrame(rows, columns=["sri", "geometry", "mp_start", "mp_end", "route_subtype"])
    df["parent_sri"] = df["sri"]
    df["name"] = df["sri"]
    return gpd.GeoDataFrame(df, geometry="geometry", crs=CRS)


@pytest.fixture
def cfg():
    c = load_config()
    c = copy.deepcopy(c)
    c["models"]["gnn"].update(max_epochs=30, patience=5, hidden=16)
    c["models"]["gbm"].update(n_estimators=50, early_stopping_rounds=10, min_child_samples=5)
    c["eval"]["bootstrap"]["n"] = 50
    c["eval"]["min_length_ft"] = 0
    c["splits"]["n_inner_val_munis"] = 1
    return c


@pytest.fixture
def grid():
    routes = grid_routes()
    return build.build(routes, tol=3.0, min_len=10.0, max_len=None)


def munis_for(seg: gpd.GeoDataFrame, n_cols: int = 5, spacing: float = 1000.0) -> gpd.GeoDataFrame:
    """Vertical strips; the middle strip is PRINCETON."""
    xmin, ymin, xmax, ymax = seg.total_bounds
    w = (xmax - xmin) / n_cols
    names = [f"M{i}" for i in range(n_cols)]
    names[n_cols // 2] = "PRINCETON"
    polys = [box(xmin - 1 + i * w, ymin - 1, xmin + (i + 1) * w + (1 if i == n_cols - 1 else 0), ymax + 1) for i in range(n_cols)]
    return gpd.GeoDataFrame({"muni": names, "muni_code": names}, geometry=polys, crs=CRS)


@pytest.fixture
def inputs(cfg) -> Inputs:
    grid = build.build(grid_routes(8), tol=3.0, min_len=10.0, max_len=None)
    seg = grid.segments
    muni = spatial.assign_municipality(seg, munis_for(seg, n_cols=7))
    region = spatial.assign_region(muni, grid.edges, "PRINCETON", 1)
    fclass = pd.DataFrame({"sri": seg["sri"], "mp_start": seg["mp_start"], "mp_end": seg["mp_end"],
                           "f_system_code": np.where(seg["sri"].str.startswith("H"), 4, 7)})
    aadt = pd.DataFrame({"sri": seg["sri"], "mp_start": seg["mp_start"], "mp_end": seg["mp_end"],
                         **{f"aadt_{y}": np.where(seg["sri"].str.startswith("H"), 8000.0, np.nan) for y in range(2009, 2016)}})
    feats = segfeat.build(seg, fclass, aadt, (2009, 2015))
    rng = np.random.default_rng(0)
    n = len(seg)
    years = rng.choice(np.r_[2001:2016, 2016:2019, 2020:2024], size=6 * n)
    crashes = pd.DataFrame({"seg_id": rng.integers(0, n, size=6 * n), "year": years,
                            "severity": rng.choice(["P", "I", "F"], size=6 * n, p=[0.7, 0.28, 0.02]),
                            "is_ped": rng.random(6 * n) < 0.05, "is_bike": rng.random(6 * n) < 0.02})
    windows = {"train": ([2001, 2015], list(range(2001, 2016))),
               "eval": ([2016, 2023], [y for y in range(2016, 2024) if y != 2019]),
               "hist": ([2001, 2023], [y for y in range(2001, 2024) if y != 2019])}
    lab = labels.build(crashes, seg["length_ft"].to_numpy(), windows)
    return Inputs(segments=seg, edges=grid.edges, features=feats, labels=lab, muni=muni, region=region)
