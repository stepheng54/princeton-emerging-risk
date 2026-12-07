"""Descriptive layer for Princeton's local streets (owner decision 2026-11-30, decisions.md).

Local (municipal) streets are outside the analysis scope: before 2020 most of their crashes lack a
usable location, so no model score, tier, or backtest claim is made for them. This layer shows only
*recorded* crashes in the years their locations are near-complete, from every placement method
(route/milepost, coordinates, street-text). It describes the record; it does not rate risk.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOCAL_CAVEAT = (
    "Recorded crashes only, not a risk rating. Local streets are outside the model's scope: crash locations on them are "
    "largely incomplete before 2020. Counts include crashes placed from street names (about 9 in 10 within one segment "
    "of the true location). Counts are per segment, so longer segments collect more; small counts vary a lot by chance."
)
CLASSES = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 10**9, "4+")]


def local_street_counts(segments: gpd.GeoDataFrame, matches: pd.DataFrame, crashes: pd.DataFrame, region: str,
                        years: tuple[int, int], subtypes: list[int]) -> gpd.GeoDataFrame:
    """Recorded crash count per local-street segment in `region` for years [y0, y1].
    matches: crash_id, seg_id, method (any placement method). crashes: crash_id, year, severity."""
    seg = segments[(segments["region"] == region) & segments["route_subtype"].isin(subtypes)]
    c = crashes.loc[crashes["year"].between(*years), ["crash_id", "severity"]]
    m = matches.dropna(subset=["seg_id"]).merge(c, on="crash_id")
    m = m[m["seg_id"].isin(seg["seg_id"])]
    out = seg[["seg_id", "sri", "name", "length_ft", "geometry"]].copy()
    cnt = m.groupby("seg_id").size()
    inj = m[m["severity"].isin(["F", "I"])].groupby("seg_id").size()
    text = m[m["method"].astype(str).str.startswith("text")].groupby("seg_id").size()
    out["recorded_crashes"] = out["seg_id"].map(cnt).fillna(0).astype(int)
    out["recorded_injury_or_fatal"] = out["seg_id"].map(inj).fillna(0).astype(int)
    out["placed_from_text"] = out["seg_id"].map(text).fillna(0).astype(int)
    out["years"] = f"{years[0]}-{years[1]}"
    out["count_class"] = pd.cut(out["recorded_crashes"], [-1, 0, 1, 3, np.inf], labels=[c[2] for c in CLASSES]).astype(str)
    out["note"] = LOCAL_CAVEAT
    return out


def local_street_map(gdf: gpd.GeoDataFrame, boundary, out_stem: Path, title: str) -> list[Path]:
    fig, ax = plt.subplots(figsize=(10, 10))
    boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
    styles = {"0": ("#d9d9d9", 0.5), "1": ("#9ecae1", 1.2), "2-3": ("#4292c6", 2.0), "4+": ("#08306b", 3.0)}
    for label, (color, lw) in styles.items():
        part = gdf[gdf["count_class"] == label]
        if len(part):
            part.plot(ax=ax, color=color, linewidth=lw, label=f"{label} recorded crashes ({len(part)} segments)")
    ax.set_axis_off()
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    fig.text(0.01, 0.01, LOCAL_CAVEAT, fontsize=8, wrap=True)
    out = []
    for ext in ("png", "pdf"):
        p = out_stem.with_suffix(f".{ext}")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=200, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out
