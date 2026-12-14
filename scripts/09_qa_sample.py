"""Hand-check sample v2 for crash-to-segment matching, covering every placement method and window.

The stage 3 sample only holds crashes with coordinates and no text-placed ones. This one is stratified
by placement kind x window, limited to in-scope segments, plus extra Princeton crashes. Crashes with no
coordinates are drawn at their matched segment's midpoint (has_coords = 0): judge those from the street
text. Writes data/interim/match_qa_sample_v2.gpkg (gitignored) and refuses to overwrite checked rows.
Usage: uv run python scripts/09_qa_sample.py
"""

import geopandas as gpd
import numpy as np
import pandas as pd

from emerging_risk import paths
from emerging_risk.pipeline import args_and_config, load_segments, require

PER_STRATUM, N_PRINCETON = 6, 12


def main() -> None:
    _, cfg = args_and_config(__doc__)
    require(paths.CRASHES, paths.MATCHES, paths.TEXT_MATCHES)
    out = paths.INTERIM / "match_qa_sample_v2.gpkg"
    if out.exists() and gpd.read_file(out, layer="crashes")["checked_ok"].notna().any():
        raise SystemExit(f"{out.name} already has hand-checked rows; not overwriting")

    seg = load_segments()
    cols = ["crash_id", "year", "muni_name", "location", "cross_street", "dist_cross_ft", "dir_cross", "sri", "mp", "road_system", "lat", "lon"]
    text = pd.read_parquet(paths.TEXT_MATCHES).dropna(subset=["seg_id"])
    m = pd.concat([pd.read_parquet(paths.MATCHES), text.assign(flag_far=False)], ignore_index=True)
    m["seg_id"] = m["seg_id"].astype(int)
    j = m[["crash_id", "seg_id", "method", "flag_far"]].merge(pd.read_parquet(paths.CRASHES, columns=cols), on="crash_id")
    scope = cfg["label_scope"]
    j = j[j["seg_id"].map(seg["route_subtype"]).isin(scope["route_subtypes"])]
    is_text = j["method"].str.startswith("text")
    j = j[~is_text | j["road_system"].isin(scope["crash_road_systems"])].copy()
    has = j["lat"].notna()
    lrs = np.where(j["flag_far"], "lrs_far_from_coords", np.where(has, "lrs_near_coords", "lrs_no_coords"))
    j["kind"] = np.where(j["method"] == "lrs", lrs, j["method"])
    j["window"] = np.where(j["year"] <= cfg["windows"]["train"][1], "train", "eval")
    j["region"] = j["seg_id"].map(seg["region"])
    pick = [g.sample(min(len(g), PER_STRATUM), random_state=cfg["seed"]) for _, g in j.groupby(["kind", "window"])]
    pr = j[(j["region"] == "test") & ~j["crash_id"].isin(pd.concat(pick)["crash_id"])]
    s = pd.concat([*pick, pr.sample(min(len(pr), N_PRINCETON), random_state=cfg["seed"])], ignore_index=True)

    has = s["lat"].notna()
    pts = gpd.GeoSeries(gpd.points_from_xy(s["lon"], s["lat"]), crs="EPSG:4326").to_crs(cfg["crs"])
    mids = seg.geometry.interpolate(0.5, normalized=True).iloc[s["seg_id"]].reset_index(drop=True)
    s["has_coords"] = has.astype(int)
    s["checked_ok"] = pd.array([None] * len(s), dtype="Int64")  # fill in QGIS: 1 = right segment, 0 = wrong
    s["checked_note"] = pd.array([None] * len(s), dtype="string")
    gpd.GeoDataFrame(s.drop(columns=["lat", "lon"]), geometry=pts.where(has, mids).values, crs=cfg["crs"]).to_file(out, layer="crashes", driver="GPKG")
    lines = seg.loc[seg["seg_id"].isin(s["seg_id"]), ["seg_id", "sri", "name", "mp_start", "mp_end", "muni", "geometry"]]
    lines.to_file(out, layer="matched_segments", driver="GPKG", mode="a")
    print(f"{len(s)} crashes -> {out.relative_to(paths.ROOT)}")
    print(s.groupby(["kind", "window"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
