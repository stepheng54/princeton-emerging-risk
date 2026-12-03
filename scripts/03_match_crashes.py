"""Stage 3: parse crash files, match crashes to segments, write the match-rate report and QA sample.

Writes data/interim/{crashes,crash_matches,unmatched_crashes}.parquet,
data/interim/match_qa_sample.gpkg (for the >=50-crash hand check in QGIS),
outputs/tables/match_report.json.
Usage: uv run python scripts/03_match_crashes.py [--force]
"""

import geopandas as gpd
import pandas as pd

from emerging_risk import paths
from emerging_risk.data import crashes, geocode, matching
from emerging_risk.pipeline import args_and_config, load_segments, write_json

QA_N = 60


def main() -> None:
    _, cfg = args_and_config(__doc__)
    years = list(range(cfg["windows"]["train"][0], cfg["windows"]["backtest"][1] + 1))
    years = [y for y in years if y not in cfg["sources"]["crashes"]["missing_years"]]
    df, parse_report = crashes.load_all(paths.RAW_CRASH_DIR, years)
    if parse_report["missing_files"]:
        raise SystemExit(f"crash files missing for {parse_report['missing_files']}; run 01_acquire_data.py")
    df.to_parquet(paths.CRASHES, index=False)
    print(f"parsed {len(df)} crashes, {len(parse_report['years'])} years")

    seg = load_segments()
    m = cfg["matching"]
    # Retired SRIs (e.g. I-95 "M" -> I-295 in 2018): calibrate old->new mileposts from crashes that
    # carry both, refuse a poor fit, then remap before matching so all years use the same route.
    aliases = []
    for old, spec in (m.get("sri_aliases") or {}).items():
        cal = matching.calibrate_alias(df, seg, old, spec["target"], cfg["crs"])
        print(f"alias {old} -> {spec['target']}: {cal}")
        if cal["n_fit"] < spec["min_fit"] or cal["median_abs_err_mi"] > spec["max_median_err_mi"]:
            raise SystemExit(f"alias calibration for {old} failed its checks: {cal}")
        aliases.append(cal)
    for sri, spec in (m.get("mp_rescales") or {}).items():
        cal = matching.calibrate_rescale(df, seg, sri, spec["through_year"], cfg["crs"])
        print(f"rescale {sri} through {spec['through_year']}: {cal}")
        if cal["n_fit"] < spec["min_fit"] or cal["median_abs_err_mi"] > spec["max_median_err_mi"]:
            raise SystemExit(f"milepost rescale for {sri} failed its checks: {cal}")
        aliases.append(cal)
    df_m = matching.apply_aliases(df, aliases)
    matches, unmatched = matching.match(df_m, seg, cfg["crs"], m["mp_tolerance_mi"], m["snap_tolerance_ft"], m["sri_check_ft"])
    matches = matches.merge(df_m[["crash_id", "sri_remapped"]], on="crash_id")
    matches.to_parquet(paths.MATCHES, index=False)
    unmatched.to_parquet(paths.UNMATCHED, index=False)

    region = seg.set_index("seg_id")["region"]
    report = matching.match_report(df, matches, unmatched, seg, region)
    report["parse"] = parse_report
    report["sri_aliases"] = aliases
    report["matched_via_alias"] = int(matches["sri_remapped"].sum())
    # Unmatched by reported municipality: reporting only; Princeton membership is decided by geometry.
    report["unmatched_by_reported_muni"] = unmatched["muni_name"].value_counts().head(20).to_dict()
    write_json(report, paths.SHARED_TABLES / "match_report.json")
    print(f"match rate {report['match_rate']:.1%}  by method {report['by_method']}  unmatched {report['unmatched_reasons']}")
    print(f"LRS matches flagged far from their lat/lon: {report['lrs_flagged_far']}")

    # Option A (variant only): place still-unmatched crashes from their street text. The name index
    # uses training-window (<= 2015) LRS crashes only. Validation re-places LRS crashes from text.
    g = cfg["geocode"]
    located = df_m.merge(matches.loc[matches["method"] == "lrs", ["crash_id"]], on="crash_id")
    located = located[located["year"] <= cfg["windows"]["train"][1]]
    idx = geocode.build_index(seg, located, g["learn_min_n"], g["learn_min_share"])
    text = geocode.geocode(df_m[df_m["crash_id"].isin(unmatched["crash_id"])], seg, idx, g["max_dist_ft"], g["cluster_ft"])
    text.to_parquet(paths.TEXT_MATCHES, index=False)
    val = geocode.validate(df_m.sample(min(len(df_m), g["validation_n"]), random_state=cfg["seed"]), matches, seg, idx,
                           pd.read_parquet(paths.ADJACENCY), max_dist_ft=g["max_dist_ft"], cluster_ft=g["cluster_ft"])
    val.to_parquet(paths.GEOCODE_VALIDATION, index=False)
    placed = val[val["placed"]]
    report["geocode"] = {
        "placed_of_unmatched": float(text["seg_id"].notna().mean()),
        "placed_n": int(text["seg_id"].notna().sum()),
        "by_method": text["method"].value_counts().to_dict(),
        "reasons": text["quality"].value_counts().to_dict(),
        "validation": {m: {"n": int((val["mode"] == m).sum()), "placed": float(val.loc[val["mode"] == m, "placed"].mean()),
                           "exact_given_placed": float(placed.loc[placed["mode"] == m, "exact"].mean()),
                           "within_1hop_given_placed": float(placed.loc[placed["mode"] == m, "within_1hop"].mean())}
                       for m in val["mode"].unique()},
    }
    write_json(report, paths.SHARED_TABLES / "match_report.json")
    print(f"text geocoding placed {report['geocode']['placed_n']} of {len(text)} unmatched crashes; validation {report['geocode']['validation']}")

    # QA sample for hand-checking: half LRS, half snap, stratified, with the matched segment geometry
    j = matches.merge(df[["crash_id", "year", "location", "cross_street", "sri", "mp", "lat", "lon"]], on="crash_id")
    j = j[j["lat"].notna()]
    sample = j.groupby("method", group_keys=False).apply(lambda g: g.sample(min(len(g), QA_N // 2), random_state=cfg["seed"]))
    pts = gpd.GeoDataFrame(sample, geometry=gpd.points_from_xy(sample["lon"], sample["lat"]), crs="EPSG:4326").to_crs(cfg["crs"])
    pts["checked_ok"] = pd.NA  # fill in by hand in QGIS: 1 = correct segment, 0 = wrong
    lines = seg.loc[seg["seg_id"].isin(sample["seg_id"]), ["seg_id", "sri", "name", "mp_start", "mp_end", "geometry"]]
    pts.to_file(paths.QA_SAMPLE, layer="crashes", driver="GPKG")
    lines.to_file(paths.QA_SAMPLE, layer="matched_segments", driver="GPKG", mode="a")
    print(f"QA sample: {len(pts)} crashes -> {paths.QA_SAMPLE.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
