"""Option A text geocoder (src/emerging_risk/data/geocode.py) on the synthetic grid.

Grid: 6 horizontal routes H000..H005 at y = 0, 1000, ... and 6 vertical V000..V005 at x = 0, 1000, ...
Here H002 is named "MAIN ST" and V001 "OAK AVENUE", V003 "US 206"; everything is in municipality TOWN.
"""

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from emerging_risk import paths
from emerging_risk.data import geocode as gc
from emerging_risk.graph import build
from tests.conftest import grid_routes

NAMES = {"H0020000__": "MAIN ST", "V0010000__": "OAK AVENUE", "V0030000__": "US 206"}


@pytest.fixture
def town():
    r = grid_routes()
    r["name"] = r["sri"].map(NAMES).fillna(r["sri"])
    seg = build.build(r, tol=3.0, min_len=10.0, max_len=None).segments
    seg["muni"] = "TOWN"
    return seg


def _crash(cid, location, cross, dist=None, direction=None, sri=None, muni="TOWN"):
    return {"crash_id": cid, "muni_name": muni, "location": location, "cross_street": cross, "sri": sri,
            "dist_cross_ft": np.nan if dist is None else float(dist), "dir_cross": direction}


def _seg_at(seg, sri, x, y):
    s = seg[seg["sri"] == sri]
    return int(s.loc[s.distance(Point(x, y)).idxmin(), "seg_id"])


def test_normalize_variants():
    assert gc.normalize("North Harrison Street") == "N HARRISON ST"
    assert gc.normalize("RT 206S") == gc.normalize("US 206") == gc.normalize("Mercer County 206") == "RTE 206"
    assert gc.normalize("ROUTE 571 SECONDARY") == "RTE 571"
    assert gc.split_names("N CLINTON AVE / S CLINTON AVE") == ["N CLINTON AVE", "S CLINTON AVE"]
    assert gc.split_names("MATTHEWS ST") == ["MATTHEWS ST"]  # 'AT' inside a word is not a separator
    assert gc.muni_key("Princeton Boro") == gc.muni_key("PRINCETON TWP") == "PRINCETON"


def test_at_intersection_lands_on_location_street(town):
    idx = gc.build_index(town)
    out = gc.geocode(pd.DataFrame([_crash("a1", "Main Street", "Oak Ave", dist=0)]), town, idx)
    r = out.iloc[0]
    assert r["quality"] == "at_intersection" and r["method"] == "text_name"
    assert town.loc[r["seg_id"], "sri"] == "H0020000__"
    # incident to the MAIN ST x OAK AVE node at (1000, 2000)
    assert town.loc[[r["seg_id"]]].distance(Point(1000, 2000)).iloc[0] < 1


def test_offset_with_direction_walks_along_street(town):
    idx = gc.build_index(town)
    c = pd.DataFrame([_crash("e1", "MAIN ST", "OAK AVE", dist=1500, direction="E"),
                      _crash("w1", "MAIN ST", "OAK AVE", dist=500, direction="W")])
    out = gc.geocode(c, town, idx).set_index("crash_id")
    assert out.loc["e1", "seg_id"] == _seg_at(town, "H0020000__", 2500, 2000)
    assert out.loc["w1", "seg_id"] == _seg_at(town, "H0020000__", 500, 2000)
    assert (out["quality"] == "offset_with_direction").all()


def test_route_number_and_sri_mode(town):
    idx = gc.build_index(town)
    c = pd.DataFrame([_crash("r1", "STATE HWY 206", "MAIN ST", dist=300, direction="N"),
                      _crash("s1", "whatever text", "MAIN ST", dist=300, direction="N", sri="V0030000__")])
    out = gc.geocode(c, town, idx).set_index("crash_id")
    want = _seg_at(town, "V0030000__", 3000, 2300)
    assert out.loc["r1", "seg_id"] == want and out.loc["r1", "method"] == "text_name"
    assert out.loc["s1", "seg_id"] == want and out.loc["s1", "method"] == "text_sri"


def test_unplaceable_crashes_get_reasons(town):
    idx = gc.build_index(town)
    c = pd.DataFrame([
        _crash("n1", "MAIN ST", None),
        _crash("n2", "NOWHERE RD", "OAK AVE"),
        _crash("n3", "MAIN ST", "NOWHERE RD"),
        _crash("n4", "MAIN ST", "OAK AVE", dist=9000, direction="E"),
        _crash("n5", "MAIN ST", "OAK AVE", muni="ELSEWHERE"),
    ])
    out = gc.geocode(c, town, idx).set_index("crash_id")
    assert out["seg_id"].isna().all()
    assert out.loc["n1", "quality"] == "no_cross_street"
    assert out.loc["n2", "quality"] == "location_street_not_found"
    assert out.loc["n3", "quality"] == "cross_street_not_found"
    assert out.loc["n4", "quality"] == "too_far_from_cross_street"
    assert out.loc["n5", "quality"] == "no_intersection_found"  # names found county-wide, node not in that municipality


def test_learned_names_only_from_given_crashes(town):
    """Location text of already-placed crashes teaches the index local names (e.g. NASSAU ST -> a route)."""
    located = pd.DataFrame({"muni_name": ["TOWN"] * 3, "location": ["NASSAU ST"] * 3, "sri": ["H0020000__"] * 3})
    assert gc.lookup(gc.build_index(town), "TOWN", "NASSAU STREET") == set()
    assert gc.lookup(gc.build_index(town, located), "TOWN", "NASSAU STREET") == {"H0020000__"}
    assert gc.lookup(gc.build_index(town, located.iloc[:2]), "TOWN", "NASSAU STREET") == set()  # below min_n


def test_validate_recovers_lrs_segment(town):
    idx = gc.build_index(town)
    true = _seg_at(town, "H0020000__", 2500, 2000)
    c = pd.DataFrame([_crash("v1", "MAIN ST", "OAK AVE", dist=1500, direction="E", sri="H0020000__")]).assign(year=2010, road_system="07")
    m = pd.DataFrame({"crash_id": ["v1"], "seg_id": [true], "method": ["lrs"]})
    edges = build.line_graph_edges(town)
    v = gc.validate(c, m, town, idx, edges)
    assert v["exact"].all() and v["within_1hop"].all()
    assert set(v["mode"]) == {"text_sri", "text_name"}


def test_variant_paths_are_separate():
    try:
        paths.set_variant("A_inscope")
        assert paths.TABLES.name == "A_inscope" and paths.FEATURES.parent.name == "A_inscope"
        assert paths.MATCHES.parent == paths.INTERIM  # interim data shared
    finally:
        paths.set_variant("B")
    assert paths.TABLES == paths.OUTPUTS / "tables" and paths.FEATURES == paths.DATA / "processed" / "features.parquet"
