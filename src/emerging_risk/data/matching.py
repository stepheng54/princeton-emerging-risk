"""Crash-to-segment matching (CLAUDE.md §7.2): the highest-risk data step.

Order of attempts for each crash:
  1. LRS: crash SRI equals a segment SRI and the crash milepost falls inside the segment's
     [mp_start, mp_end] (with `mp_tolerance_mi` slack). If several segments qualify (milepost exactly
     on a boundary), the one whose midpoint milepost is closest wins. If the crash also has a valid
     lat/lon farther than `sri_check_ft` from the chosen segment, the match is kept but flagged.
  2. Coordinates: nearest segment within `snap_tolerance_ft` of the crash lat/lon (EPSG:3424).
Crashes matched by neither are returned separately with a reason and are never silently dropped.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from emerging_risk.splits import divided

UNMATCHED_REASONS = ("no_location", "sri_not_in_network_no_coords", "beyond_snap_tolerance")


def _lrs_match(crashes: pd.DataFrame, segments: pd.DataFrame, tol_mi: float) -> pd.DataFrame:
    c = crashes.loc[crashes["sri"].notna() & crashes["mp"].notna(), ["crash_id", "sri", "mp"]]
    s = segments[["seg_id", "sri", "mp_start", "mp_end"]]
    j = c.merge(s, on="sri", how="inner")
    j = j[(j["mp"] >= j["mp_start"] - tol_mi) & (j["mp"] <= j["mp_end"] + tol_mi)].copy()
    j["mid_gap"] = (j["mp"] - (j["mp_start"] + j["mp_end"]) / 2).abs()
    j = j.sort_values(["crash_id", "mid_gap"]).drop_duplicates("crash_id")
    return j[["crash_id", "seg_id"]]


def calibrate_alias(crashes: pd.DataFrame, segments: gpd.GeoDataFrame, old_sri: str, target_sri: str, crs: str, max_dist_ft: float = 200.0) -> dict:
    """Fit target_mp = a + b * old_mp for a retired SRI (e.g. I-95 "M" renumbered to I-295 in 2018).

    Uses only crashes coded with the old SRI that also carry a milepost AND a lat/lon: each is
    projected onto the nearest target-route segment (within max_dist_ft) to read its milepost on the
    current network. Robust (Theil-Sen) fit; the residuals are returned so the caller can reject a
    poor calibration. Coordinates are only used here; no crash is placed by this function.
    """
    from scipy.stats import theilslopes

    q = crashes[(crashes["sri"] == old_sri) & crashes["mp"].notna() & crashes["lat"].notna() & crashes["lon"].notna()]
    t = segments.loc[segments["sri"] == target_sri, ["mp_start", "mp_end", "geometry"]]
    out = {"old_sri": old_sri, "target_sri": target_sri, "n_old": int((crashes["sri"] == old_sri).sum()), "n_fit": 0}
    if len(q) < 2 or t.empty:
        return out
    pts = gpd.GeoDataFrame(q[["mp"]], geometry=gpd.points_from_xy(q["lon"], q["lat"]), crs="EPSG:4326").to_crs(crs)
    j = gpd.sjoin_nearest(pts, t, max_distance=max_dist_ft)
    j = j[~j.index.duplicated()]
    if len(j) < 2:
        return out
    frac = np.array([t.geometry.loc[i].project(p, normalized=True) for i, p in zip(j["index_right"], j.geometry)])
    new_mp = j["mp_start"].to_numpy() + frac * (j["mp_end"] - j["mp_start"]).to_numpy()
    b, a, _, _ = theilslopes(new_mp, j["mp"].to_numpy())
    r = np.abs(new_mp - (a + b * j["mp"].to_numpy()))
    out.update(n_fit=len(j), a=float(a), b=float(b), median_abs_err_mi=float(np.median(r)), p90_abs_err_mi=float(np.quantile(r, 0.9)))
    return out


def calibrate_rescale(crashes: pd.DataFrame, segments: gpd.GeoDataFrame, sri: str, through_year: int, crs: str) -> dict:
    """Fit current_mp = a + b * recorded_mp for one route's crashes up to `through_year` (an older
    milepost scale on the same route). Same fit and checks as calibrate_alias."""
    old = crashes[crashes["year"] <= through_year]
    out = calibrate_alias(old, segments, sri, sri, crs)
    out["through_year"] = int(through_year)
    return out


def apply_aliases(crashes: pd.DataFrame, aliases: list[dict]) -> pd.DataFrame:
    """Rewrite sri/mp of crashes on retired SRIs, or on an older milepost scale of the same route
    (entries with `through_year`), using fitted calibrations. Adds `sri_remapped`."""
    crashes = crashes.copy()
    crashes["sri_remapped"] = False
    for al in aliases:
        m = crashes["sri"] == al["old_sri"]
        if "through_year" in al:
            m &= crashes["year"] <= al["through_year"]
        crashes.loc[m, "mp"] = al["a"] + al["b"] * crashes.loc[m, "mp"]
        crashes.loc[m, "sri"] = al["target_sri"]
        crashes.loc[m, "sri_remapped"] = True
    return crashes


def match(
    crashes: pd.DataFrame,
    segments: gpd.GeoDataFrame,
    crs: str,
    mp_tolerance_mi: float = 0.01,
    snap_tolerance_ft: float = 75.0,
    sri_check_ft: float = 500.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (matches, unmatched). matches: crash_id, seg_id, method, dist_ft, flag_far."""
    crashes = crashes.copy()
    has_xy = crashes["lat"].notna() & crashes["lon"].notna()
    pts = gpd.GeoSeries(
        gpd.points_from_xy(crashes["lon"], crashes["lat"]), index=crashes.index, crs="EPSG:4326"
    ).to_crs(crs)
    pts[~has_xy] = None
    crashes["geometry"] = pts
    seg_geom = segments.set_index("seg_id").geometry

    # 1. LRS, never onto the extra lines of divided roads (SECONDARY sides, Turnpike EXPRESS lanes).
    # Their own milepost scale runs from the other end, while crash mileposts coded with their SRI
    # are on the primary scale: 248 of 272 such matches (all 2020-23) were > 500 ft from their own
    # coordinates (docs/data-notes.md, 2026-12-02). Those crashes fall through to the coordinate snap.
    extra = divided.is_extra_line(segments) if "name" in segments else np.zeros(len(segments), bool)
    lrs = _lrs_match(crashes, segments[~extra], mp_tolerance_mi)
    lrs = lrs.merge(crashes[["crash_id", "geometry"]], on="crash_id", how="left")
    d = np.full(len(lrs), np.nan)
    ok = lrs["geometry"].notna().to_numpy()
    if ok.any():
        d[ok] = gpd.GeoSeries(lrs.loc[ok, "geometry"].values, crs=crs).distance(
            gpd.GeoSeries(seg_geom.loc[lrs.loc[ok, "seg_id"]].values, crs=crs), align=False
        ).to_numpy()
    lrs["dist_ft"] = d
    lrs["method"] = "lrs"
    lrs["flag_far"] = lrs["dist_ft"] > sri_check_ft

    # 2. Coordinate snap for everything LRS did not place
    rest = crashes[~crashes["crash_id"].isin(lrs["crash_id"]) & has_xy]
    rest_g = gpd.GeoDataFrame(rest[["crash_id"]], geometry=rest["geometry"].values, crs=crs)
    near = gpd.sjoin_nearest(
        rest_g, segments[["seg_id", "geometry"]], how="left", max_distance=snap_tolerance_ft, distance_col="dist_ft"
    )
    near = near.sort_values(["crash_id", "dist_ft", "seg_id"]).drop_duplicates("crash_id")
    snapped = near[near["seg_id"].notna()].copy()
    snapped["seg_id"] = snapped["seg_id"].astype(int)
    snapped["method"] = "snap"
    snapped["flag_far"] = False

    cols = ["crash_id", "seg_id", "method", "dist_ft", "flag_far"]
    matches = pd.concat([lrs[cols], snapped[cols]], ignore_index=True)

    # Unmatched, with a reason
    um = crashes[~crashes["crash_id"].isin(matches["crash_id"])].copy()
    sri_known = um["sri"].isin(set(segments["sri"]))
    reason = np.where(
        um["lat"].notna(),
        "beyond_snap_tolerance",
        np.where(um["sri"].notna() & um["mp"].notna() & ~sri_known, "sri_not_in_network_no_coords", "no_location"),
    )
    # A known SRI whose milepost fell outside every segment and with no coords also lands here:
    reason = np.where((reason == "no_location") & um["sri"].notna() & sri_known, "mp_out_of_range_no_coords", reason)
    extra_sri = um["sri"].isin(set(segments.loc[extra, "sri"]))
    reason = np.where((reason == "mp_out_of_range_no_coords") & extra_sri, "extra_line_sri_no_coords", reason)
    um["reason"] = reason
    unmatched = um.drop(columns="geometry")
    assert len(matches) + len(unmatched) == len(crashes), "every crash must be matched or logged"
    assert matches["crash_id"].is_unique
    return matches, unmatched


def match_report(crashes: pd.DataFrame, matches: pd.DataFrame, unmatched: pd.DataFrame, segments: pd.DataFrame, region: pd.Series) -> dict:
    """Match rates overall, by method, year, functional class, and region (Princeton vs rest)."""
    m = crashes[["crash_id", "year"]].merge(matches, on="crash_id", how="left")
    m["matched"] = m["seg_id"].notna()
    seg_attr = segments.set_index("seg_id")
    rep = {
        "crashes": len(crashes),
        "matched": int(m["matched"].sum()),
        "match_rate": float(m["matched"].mean()),
        "by_method": matches["method"].value_counts().to_dict(),
        "lrs_flagged_far": int(matches["flag_far"].sum()),
        "by_year": m.groupby("year")["matched"].mean().round(4).to_dict(),
        "unmatched_reasons": unmatched["reason"].value_counts().to_dict(),
    }
    mm = matches.merge(seg_attr[["f_system"]] if "f_system" in seg_attr else seg_attr[[]], left_on="seg_id", right_index=True, how="left")
    if "f_system" in mm:
        rep["matched_by_f_system"] = mm["f_system"].value_counts(dropna=False).sort_index().to_dict()
    rep["matched_by_region"] = matches["seg_id"].map(region).value_counts().to_dict()
    return rep
