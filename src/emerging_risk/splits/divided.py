"""Divided roads: NJDOT draws some as extra lines (SECONDARY side, Turnpike EXPRESS lanes) beside a
primary line, but crash reports are coded almost only to the primary's SRI. Extra lines therefore
show no history for coding reasons. Rule, structural only (no crash counts): extra lines carry no
label, and the few crashes placed on them move to the nearest segment of the parent route."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd


def is_extra_line(seg: pd.DataFrame) -> np.ndarray:
    return seg["name"].fillna("").str.upper().str.contains(r"\b(?:SECONDARY|EXPRESS)\b").to_numpy(bool)


def parent_map(seg: gpd.GeoDataFrame, extra: np.ndarray, max_dist_ft: float) -> pd.Series:
    """seg_id of an extra line -> seg_id of the nearest parent-route segment (by midpoint)."""
    out: dict[int, int] = {}
    primary = seg[~extra]
    for parent, g in seg[extra].groupby("parent_sri"):
        p = primary[primary["sri"] == parent]
        if p.empty:
            continue
        mids = gpd.GeoDataFrame(
            {"seg_id": g["seg_id"].to_numpy()}, geometry=g.geometry.interpolate(0.5, normalized=True).values, crs=seg.crs
        )
        near = p[["seg_id", "geometry"]].rename(columns={"seg_id": "to"})
        j = gpd.sjoin_nearest(mids, near, max_distance=max_dist_ft)
        j = j.sort_values(["seg_id", "to"]).drop_duplicates("seg_id")
        out.update(zip(j["seg_id"].astype(int), j["to"].astype(int)))
    return pd.Series(out, dtype="int64")


def reassign(matched: pd.DataFrame, extra_ids: np.ndarray, pmap: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Move crashes off extra lines; those without a parent segment in range are dropped and counted."""
    on_extra = matched["seg_id"].isin(extra_ids)
    to = matched["seg_id"].map(pmap)
    lost = on_extra & to.isna()
    out = matched.copy()
    out["seg_id"] = np.where(on_extra, to, matched["seg_id"])
    out = out[~lost].copy()
    out["seg_id"] = out["seg_id"].astype(int)
    report = {
        "on_extra_lines": int(on_extra.sum()),
        "moved_to_parent": int((on_extra & ~lost).sum()),
        "no_parent_dropped": int(lost.sum()),
    }
    return out, report
