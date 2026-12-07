"""Stage 8: three-tier Princeton screening map (PNG/PDF) and styled GeoPackage for QGIS.

Uses GNN predictions if stage 6 has run, otherwise the LightGBM baseline (so a first map exists early).
Writes outputs/maps/princeton_tiers.{png,pdf} and outputs/qgis/princeton_screening.gpkg
(+ .qml), the local-street layer, and princeton_screening.qgs (QGIS project), in the variant's folder.
Usage: uv run python scripts/08_make_maps.py [--model gnn|gbm]
"""

import pandas as pd

from emerging_risk import paths
from emerging_risk.data import boundaries
from emerging_risk.pipeline import args_and_config, load_inputs, write_json
from emerging_risk.viz import descriptive, export, maps, qgis_project, tiers


def main() -> None:
    a, cfg = args_and_config(__doc__, extra=lambda ap: ap.add_argument("--model", default=None))
    inp = load_inputs()
    files = sorted(paths.PROCESSED.glob("predictions_*.parquet"))
    pred = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pred = pred[pred["fold"] == "princeton"]
    model = a.model or ("gnn" if (pred["model"] == "gnn").any() else "gbm")

    hist = inp.labels.set_index("seg_id")["hist_count"]
    t = tiers.assign(pred, hist, cfg, model=model, length_ft=inp.features.set_index("seg_id")["length_ft"],
                     labeled=pd.Series(inp.labeled, index=inp.labels["seg_id"]))
    seg = inp.segments[["seg_id", "sri", "name", "mp_start", "mp_end", "length_ft", "geometry"]]
    gdf = seg.merge(t, on="seg_id")
    gdf["model"] = model
    gdf["caveat"] = maps.CAVEAT

    princeton = boundaries.municipalities(cfg)
    princeton = princeton[princeton["muni"] == cfg["region"]["test_municipality"]]
    maps.tier_map(gdf, princeton, paths.MAPS / "princeton_tiers")
    export.write_gpkg(gdf, paths.QGIS / "princeton_screening.gpkg")

    # Descriptive local-street layer (no model, no tier): recorded crashes 2020-2023, all placement methods.
    d = cfg["descriptive_local"]
    allm = pd.read_parquet(paths.MATCHES)[["crash_id", "seg_id", "method"]]
    if paths.TEXT_MATCHES.exists():
        allm = pd.concat([allm, pd.read_parquet(paths.TEXT_MATCHES)[["crash_id", "seg_id", "method"]]], ignore_index=True)
    seg_all = inp.segments.assign(region=inp.region.to_numpy())
    local = descriptive.local_street_counts(seg_all, allm, pd.read_parquet(paths.CRASHES, columns=["crash_id", "year", "severity"]),
                                            "test", tuple(d["years"]), d["route_subtypes"])
    descriptive.local_street_map(local, princeton, paths.MAPS / "princeton_local_streets_recorded",
                                 f"Princeton local streets: recorded crashes {d['years'][0]}-{d['years'][1]} (descriptive, not a risk rating)")
    local.to_file(paths.QGIS / "princeton_local_streets_recorded.gpkg", layer="local_streets_recorded", driver="GPKG")
    qgis_project.write(paths.QGIS, gdf.total_bounds, cfg["crs"], maps.CAVEAT)
    print(f"local streets: {len(local)} segments, {local['recorded_crashes'].sum()} recorded crashes "
          f"({local['placed_from_text'].sum()} placed from text); classes {local['count_class'].value_counts().to_dict()}")

    summary = gdf.groupby(["tier", "confidence"]).size().unstack(fill_value=0)
    write_json({"model": model, "counts": summary.to_dict()}, paths.TABLES / "tier_summary.json")
    print(f"model={model}\n{summary}")
    top = gdf[gdf["tier"] == "emerging"].sort_values("score", ascending=False).head(15)
    print("\nTop emerging-tier candidates (each needs field verification):")
    print(top[["name", "sri", "mp_start", "mp_end", "score", "top_share", "confidence", "history"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
