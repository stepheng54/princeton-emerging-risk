"""Graph construction: splitting at intersections, overpasses, T-junctions, mileposts, k-hop."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from emerging_risk.graph import build
from tests.conftest import CRS, grid_routes


def test_grid_splits_at_every_crossing(grid):
    # 6 horizontal + 6 vertical routes, each crossed 6 times -> 5 segments each
    assert len(grid.segments) == 12 * 5
    assert grid.stats["components"] == 1
    assert grid.stats["unnoded_crossings"] == 0


def test_interior_intersection_degree(grid):
    seg = grid.segments
    # an interior intersection has 4 segment ends
    assert seg[["deg_u", "deg_v"]].max().max() == 4
    # in the line graph, a segment between two interior intersections touches 3 + 3 others
    deg = np.bincount(np.r_[grid.edges["src"], grid.edges["dst"]], minlength=len(seg))
    assert deg.max() == 6


def test_overpass_not_connected():
    routes = grid_routes(3)
    # crosses both vertical routes at y=1500 where they have no vertex: a grade separation
    over = gpd.GeoDataFrame({"sri": ["OVER____00__"], "parent_sri": ["OVER____00__"], "name": ["over"], "route_subtype": [1],
                             "mp_start": [0.0], "mp_end": [1.0]}, geometry=[LineString([(-500, 1500), (2500, 1500)])], crs=CRS)
    sg = build.build(pd.concat([routes, over], ignore_index=True), tol=3.0, min_len=10.0, max_len=None)
    ov = sg.segments[sg.segments["sri"] == "OVER____00__"]
    assert len(ov) == 1, "an overpass must not be split where it crosses without a shared vertex"
    sid = ov["seg_id"].iloc[0]
    assert not ((sg.edges["src"] == sid) | (sg.edges["dst"] == sid)).any()
    assert sg.stats["unnoded_crossings"] == 3


def test_t_junction_splits_through_road():
    routes = grid_routes(3)
    t = gpd.GeoDataFrame({"sri": ["TEE_____00__"], "parent_sri": ["TEE_____00__"], "name": ["tee"], "route_subtype": [7],
                          "mp_start": [0.0], "mp_end": [0.1]}, geometry=[LineString([(1500, 2000), (1500, 2600)])], crs=CRS)
    sg = build.build(pd.concat([routes, t], ignore_index=True), tol=3.0, min_len=10.0, max_len=None)
    top = sg.segments[sg.segments["sri"] == "H0020000__"]
    assert len(top) == 3, "the through road must be split where the T meets it (no vertex there)"
    tee = sg.segments.loc[sg.segments["sri"] == "TEE_____00__", "seg_id"].iloc[0]
    nbrs = set(sg.edges.loc[sg.edges["src"] == tee, "dst"]) | set(sg.edges.loc[sg.edges["dst"] == tee, "src"])
    assert set(top["seg_id"]) & nbrs


def test_mileposts_contiguous_and_cover_route(grid):
    for sri, g in grid.segments.groupby("sri"):
        g = g.sort_values("mp_start")
        assert np.isclose(g["mp_start"].iloc[0], 0.0)
        assert np.isclose(g["mp_end"].iloc[-1], 5000 / 5280)
        assert np.allclose(g["mp_start"].to_numpy()[1:], g["mp_end"].to_numpy()[:-1])


def test_max_length_split():
    sg = build.build(grid_routes(2), tol=3.0, min_len=10.0, max_len=400.0)
    assert sg.segments["length_ft"].max() <= 400.0 + 1e-6
    assert np.isclose(sg.segments["length_ft"].sum(), 4 * 1000.0)


def test_k_hop(grid):
    n = len(grid.segments)
    m0 = build.k_hop(grid.edges, np.array([0]), 0, n)
    m1 = build.k_hop(grid.edges, np.array([0]), 1, n)
    m2 = build.k_hop(grid.edges, np.array([0]), 2, n)
    assert m0.sum() == 1 and m1.sum() > 1 and m2.sum() > m1.sum()
    assert (m1 <= m2).all()
