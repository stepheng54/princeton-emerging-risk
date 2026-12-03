"""Crash-to-segment matcher (CLAUDE.md §7.2)."""

import geopandas as gpd
import numpy as np
import pandas as pd

from emerging_risk.data import matching
from tests.conftest import CRS


def _crashes(rows):
    df = pd.DataFrame(rows, columns=["crash_id", "sri", "mp", "x", "y"])
    has = df["x"].notna()
    ll = gpd.GeoSeries(gpd.points_from_xy(df.loc[has, "x"], df.loc[has, "y"]), crs=CRS).to_crs("EPSG:4326")
    df["lon"], df["lat"] = np.nan, np.nan
    df.loc[has, "lon"] = ll.x.to_numpy()
    df.loc[has, "lat"] = ll.y.to_numpy()
    return df.drop(columns=["x", "y"])


def _seg_of(grid, sri, mp):
    s = grid.segments
    r = s[(s["sri"] == sri) & (s["mp_start"] <= mp) & (s["mp_end"] >= mp)]
    return int(r.iloc[0]["seg_id"])


def test_lrs_match(grid):
    mp = 1500 / 5280  # middle of the 2nd segment of H000
    c = _crashes([("a", "H0000000__", mp, np.nan, np.nan)])
    m, u = matching.match(c, grid.segments, CRS)
    assert len(u) == 0
    assert m.iloc[0]["method"] == "lrs"
    assert m.iloc[0]["seg_id"] == _seg_of(grid, "H0000000__", mp)


def test_lrs_flags_far_coordinates(grid):
    c = _crashes([("a", "H0000000__", 1500 / 5280, 1500.0, 4000.0)])  # coords 4000 ft away
    m, _ = matching.match(c, grid.segments, CRS, sri_check_ft=500)
    assert bool(m.iloc[0]["flag_far"])


def test_lrs_never_targets_extra_lines(grid):
    """A crash coded to a SECONDARY line's SRI is placed by its coordinates, not by milepost."""
    seg = grid.segments.copy()
    seg["name"] = np.where(seg["sri"] == "H0000000__", "H0 SECONDARY", "other")
    mp = 1500 / 5280
    target = _seg_of(grid, "H0000000__", mp)
    c = _crashes([("a", "H0000000__", mp, 2500.0, 2030.0), ("b", "H0000000__", mp, np.nan, np.nan)])
    m, u = matching.match(c, seg, CRS, snap_tolerance_ft=75)
    a = m.set_index("crash_id").loc["a"]
    assert a["method"] == "snap" and a["seg_id"] != target
    assert u.set_index("crash_id").loc["b", "reason"] == "extra_line_sri_no_coords"


def test_snap_within_tolerance(grid):
    c = _crashes([("b", None, np.nan, 2500.0, 2030.0)])  # 30 ft off H002, between x=2000..3000
    m, u = matching.match(c, grid.segments, CRS, snap_tolerance_ft=75)
    assert len(u) == 0 and m.iloc[0]["method"] == "snap"
    assert m.iloc[0]["seg_id"] == _seg_of(grid, "H0020000__", 2500 / 5280)
    assert 25 < m.iloc[0]["dist_ft"] < 35


def test_beyond_tolerance_is_logged_unmatched(grid):
    c = _crashes([("c", None, np.nan, 2500.0, 2400.0), ("d", None, np.nan, np.nan, np.nan),
                  ("e", "ZZZZ0000__", 0.1, np.nan, np.nan), ("f", "H0000000__", 9.0, np.nan, np.nan)])
    m, u = matching.match(c, grid.segments, CRS, snap_tolerance_ft=75)
    assert len(m) == 0
    reasons = dict(zip(u["crash_id"], u["reason"]))
    assert reasons == {"c": "beyond_snap_tolerance", "d": "no_location",
                       "e": "sri_not_in_network_no_coords", "f": "mp_out_of_range_no_coords"}


def test_every_crash_accounted_and_unique(grid):
    rng = np.random.default_rng(1)
    rows = [(f"r{i}", None, np.nan, rng.uniform(0, 5000), rng.uniform(0, 5000)) for i in range(200)]
    c = _crashes(rows)
    m, u = matching.match(c, grid.segments, CRS, snap_tolerance_ft=75)
    assert len(m) + len(u) == 200
    assert m["crash_id"].is_unique
    assert set(m["crash_id"]).isdisjoint(set(u["crash_id"]))


def test_alias_calibration_recovers_reversed_mileposts(grid):
    """A retired SRI whose old mileposts run backwards against the current route (as I-95 M -> I-295)."""
    s = grid.segments[grid.segments["sri"] == "H0000000__"]
    lo, hi = s["mp_start"].min(), s["mp_end"].max()
    rows = []
    for i, new_mp in enumerate(np.linspace(lo + 0.01, hi - 0.01, 40)):
        seg = s[(s["mp_start"] <= new_mp) & (s["mp_end"] >= new_mp)].iloc[0]
        frac = (new_mp - seg["mp_start"]) / (seg["mp_end"] - seg["mp_start"])
        p = seg.geometry.interpolate(frac, normalized=True)
        rows.append((f"c{i}", "OLD_______", 5.0 - new_mp, p.x, p.y))
    c = _crashes(rows)
    cal = matching.calibrate_alias(c, grid.segments, "OLD_______", "H0000000__", CRS)
    assert cal["n_fit"] == 40
    assert abs(cal["a"] - 5.0) < 1e-3 and abs(cal["b"] + 1.0) < 1e-3
    # Remapped crashes without coordinates now match by LRS onto the right segment
    c2 = matching.apply_aliases(c.assign(lat=np.nan, lon=np.nan), [cal])
    m, u = matching.match(c2, grid.segments, CRS)
    assert len(u) == 0 and (m["method"] == "lrs").all()
    assert c2["sri_remapped"].all()


def test_rescale_shifts_only_old_years(grid):
    """Same route, older milepost scale (as CR 638 before 2012): early crashes are shifted, later ones untouched."""
    s = grid.segments[grid.segments["sri"] == "H0000000__"]
    lo, hi = s["mp_start"].min(), s["mp_end"].max()
    rows = []
    for i, new_mp in enumerate(np.linspace(lo + 0.15, hi - 0.01, 30)):
        seg = s[(s["mp_start"] <= new_mp) & (s["mp_end"] >= new_mp)].iloc[0]
        p = seg.geometry.interpolate((new_mp - seg["mp_start"]) / (seg["mp_end"] - seg["mp_start"]), normalized=True)
        rows.append((f"c{i}", "H0000000__", new_mp - 0.1, p.x, p.y))
    c = _crashes(rows).assign(year=2008)
    later = c.assign(crash_id=c["crash_id"] + "_late", year=2020, mp=c["mp"] + 0.1)
    both = pd.concat([c, later], ignore_index=True)
    cal = matching.calibrate_rescale(both, grid.segments, "H0000000__", 2011, CRS)
    assert cal["n_fit"] == 30 and abs(cal["a"] - 0.1) < 1e-3 and abs(cal["b"] - 1.0) < 1e-3
    out = matching.apply_aliases(both, [cal])
    assert np.allclose(out.loc[out["year"] <= 2011, "mp"], c["mp"] + 0.1, atol=1e-3)
    assert np.allclose(out.loc[out["year"] > 2011, "mp"], later["mp"])
    assert out.loc[out["year"] > 2011, "sri_remapped"].eq(False).all()
