"""Per-segment structural features (CLAUDE.md §7.3). Crash history is never a feature (§6).

Available from public NJDOT layers and used:
  length, route subtype, functional class, AADT (+ missing flag), intersection degree at each end,
  dead-end flag, sinuosity, ramp flag, divided-highway secondary-direction flag.
Not available consistently in public data (documented gaps, not silently imputed):
  posted speed limit, lane count, intersection control type (signal/stop). The crash table's
  "Posted Speed" field is NOT used: it exists only where crashes happened, which would leak history.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

ROUTE_SUBTYPES = [1, 2, 3, 5, 6, 7, 8]  # observed in Mercer; meanings [VERIFY] (domain unpublished)
F_SYSTEMS = [1, 2, 3, 4, 5, 6, 7]       # FHWA functional class 1=Interstate ... 7=Local


def join_events(segments: pd.DataFrame, events: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """For each segment, take the event row on the same SRI with the largest milepost overlap."""
    s = segments[["seg_id", "sri", "mp_start", "mp_end"]]
    e = events[["sri", "mp_start", "mp_end", *value_cols]]
    j = s.merge(e, on="sri", suffixes=("", "_e"))
    j["overlap"] = np.minimum(j["mp_end"], j["mp_end_e"]) - np.maximum(j["mp_start"], j["mp_start_e"])
    # zero-length segments: accept an event that contains the point
    j = j[(j["overlap"] > 0) | ((j["mp_end"] == j["mp_start"]) & (j["overlap"] >= 0))]
    j = j.sort_values(["seg_id", "overlap"], ascending=[True, False]).drop_duplicates("seg_id")
    return segments[["seg_id"]].merge(j[["seg_id", *value_cols]], on="seg_id", how="left")


def aadt_mean(aadt: pd.DataFrame, years: tuple[int, int]) -> pd.Series:
    cols = [f"aadt_{y}" for y in range(years[0], years[1] + 1) if f"aadt_{y}" in aadt.columns]
    if not cols:
        raise ValueError(f"no AADT columns for years {years}")
    vals = aadt[cols].apply(pd.to_numeric, errors="coerce").where(lambda v: v > 0)
    return vals.mean(axis=1)


def build(segments: gpd.GeoDataFrame, fclass: pd.DataFrame, aadt: pd.DataFrame, aadt_years: tuple[int, int]) -> pd.DataFrame:
    f = segments[["seg_id"]].copy()
    f["length_ft"] = segments["length_ft"].to_numpy()
    f["log_length"] = np.log(segments["length_ft"].clip(lower=1.0)).to_numpy()

    fc = join_events(segments, fclass, ["f_system_code"]).rename(columns={"f_system_code": "f_system"})
    f["f_system"] = pd.to_numeric(fc["f_system"], errors="coerce").to_numpy()
    for k in F_SYSTEMS:
        f[f"fsys_{k}"] = (f["f_system"] == k).astype(np.float32)
    f["fsys_missing"] = f["f_system"].isna().astype(np.float32)

    a = aadt.copy()
    a["aadt_feat"] = aadt_mean(a, aadt_years)
    a = a[a["aadt_feat"].notna()]
    aj = join_events(segments, a, ["aadt_feat"])
    f["aadt"] = aj["aadt_feat"].to_numpy()  # NaN where missing; imputed later, fit on train only
    f["aadt_missing"] = f["aadt"].isna().astype(np.float32)

    rs = pd.to_numeric(segments["route_subtype"], errors="coerce")
    for k in ROUTE_SUBTYPES:
        f[f"subtype_{k}"] = (rs == k).astype(np.float32).to_numpy()
    f["is_ramp"] = (rs == 8).astype(np.float32).to_numpy()
    # Divided highways carry the second direction as a separate SRI ending in a direction letter
    f["is_secondary_dir"] = (~segments["sri"].str[8:10].eq("__")).astype(np.float32).to_numpy()

    du, dv = segments["deg_u"].to_numpy(), segments["deg_v"].to_numpy()
    f["deg_max"] = np.maximum(du, dv).astype(np.float32)
    f["deg_min"] = np.minimum(du, dv).astype(np.float32)
    f["dead_end"] = (np.minimum(du, dv) == 1).astype(np.float32)
    f["n_major_ends"] = ((du >= 4).astype(int) + (dv >= 4).astype(int)).astype(np.float32)

    geom = segments.geometry.values
    chord = shapely.distance(shapely.get_point(geom, 0), shapely.get_point(geom, -1))
    f["sinuosity"] = np.clip(segments["length_ft"].to_numpy() / np.maximum(chord, 1.0), 1.0, 5.0)
    return f


# Columns passed to models. f_system/aadt raw columns are excluded (one-hots / transformed versions used).
BASE_FEATURES = (
    ["log_length", "aadt_log", "aadt_missing", "fsys_missing", "is_ramp", "is_secondary_dir",
     "deg_max", "deg_min", "dead_end", "n_major_ends", "sinuosity"]
    + [f"fsys_{k}" for k in F_SYSTEMS]
    + [f"subtype_{k}" for k in ROUTE_SUBTYPES]
)
