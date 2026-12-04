"""Stage 4: structural features, labels per window, and the split table, with leakage checks.

Writes data/processed/{features,labels,splits}.parquet and outputs/tables/feature_report.json.
Usage: uv run python scripts/04_build_features.py
"""

import numpy as np
import pandas as pd

from emerging_risk import paths
from emerging_risk.data import roads
from emerging_risk.features import segment
from emerging_risk.pipeline import args_and_config, load_segments, require, write_json
from emerging_risk.splits import divided, labels, temporal


def main() -> None:
    _, cfg = args_and_config(__doc__)
    require(paths.CRASHES, paths.MATCHES)
    w = cfg["windows"]
    temporal.assert_feature_years(cfg["features"]["aadt_years"], w["train"])

    seg = load_segments()
    feats = segment.build(seg, roads.load_events(cfg, "functional_class"), roads.load_events(cfg, "aadt"), tuple(cfg["features"]["aadt_years"]))
    assert not any(c.startswith(("count", "train_", "eval_", "hist")) for c in feats.columns), "crash history must not be a feature"

    crashes = pd.read_parquet(paths.CRASHES)
    matched = pd.read_parquet(paths.MATCHES)[["crash_id", "seg_id", "method"]]
    if cfg["variants"][cfg["label_variant"]].get("text_matches"):
        require(paths.TEXT_MATCHES)
        text = pd.read_parquet(paths.TEXT_MATCHES).dropna(subset=["seg_id"])[["crash_id", "seg_id", "method"]]
        assert not text["crash_id"].isin(matched["crash_id"]).any(), "text matches must only cover crashes LRS/snap left unmatched"
        matched = pd.concat([matched, text.astype({"seg_id": int})], ignore_index=True)
        print(f"[variant {cfg['label_variant']}] + {len(text)} crashes placed from street text")
    matched = matched.merge(crashes[["crash_id", "year", "severity", "is_ped", "is_bike", "road_system"]], on="crash_id")
    scope = cfg["label_scope"]
    n_all = len(matched)
    var = cfg["variants"][cfg["label_variant"]]
    is_text = matched["method"].astype(str).str.startswith("text")
    text_ok = matched["road_system"].isin(scope["crash_road_systems"])
    placed_ok = matched["road_system"].isin(var.get("placed_road_systems", scope["crash_road_systems"]))
    matched = matched[np.where(is_text, text_ok, placed_ok)]
    print(f"label scope: kept {len(matched)} of {n_all} matched crashes (road systems {scope['crash_road_systems']})")
    available = set(crashes["year"].unique().tolist())
    missing = cfg["sources"]["crashes"]["missing_years"]
    windows = {
        "train": (w["train"], temporal.window_years(w["train"], missing, available)),
        "eval": (w["backtest"], temporal.window_years(w["backtest"], missing, available)),
        "hist": ([w["train"][0], w["backtest"][1]], temporal.window_years([w["train"][0], w["backtest"][1]], missing, available)),
    }
    extra, div_report = np.zeros(len(seg), bool), None
    if var.get("divided_fix"):
        extra = divided.is_extra_line(seg)
        pmap = divided.parent_map(seg, extra, scope["divided_max_dist_ft"])
        matched, div_report = divided.reassign(matched, seg.loc[extra, "seg_id"].to_numpy(), pmap)
        print(f"divided roads: {int(extra.sum())} extra-line segments unlabeled; crashes {div_report}")
    lab = labels.build(matched, seg["length_ft"].to_numpy(), windows, cfg["labels"]["severity_weights"])
    splits = seg[["seg_id", "muni", "region"]].copy()
    splits["labeled"] = seg["route_subtype"].isin(scope["route_subtypes"]).to_numpy() & ~extra

    feats.to_parquet(paths.FEATURES, index=False)
    lab.to_parquet(paths.LABELS, index=False)
    splits.to_parquet(paths.SPLITS, index=False)

    aadt_cov = feats.assign(region=seg["region"]).groupby(["region", "f_system"], dropna=False)["aadt_missing"].agg(["mean", "size"])
    report = {
        "windows": {k: {"window": v[0], "years_used": v[1]} for k, v in windows.items()},
        "aadt_missing_rate_overall": float(feats["aadt_missing"].mean()),
        "aadt_missing_by_region": feats.assign(region=seg["region"]).groupby("region")["aadt_missing"].mean().to_dict(),
        "aadt_missing_by_region_fsystem": {f"{r}|{f}": {"missing": float(v["mean"]), "n": int(v["size"])} for (r, f), v in aadt_cov.iterrows()},
        "fsystem_missing_rate": float(feats["fsys_missing"].mean()),
        "label_totals": {c: float(lab[c].sum()) for c in lab.columns if c.endswith("_count")},
        "zero_share_train": float((lab["train_count"] == 0).mean()),
        "label_scope": scope,
        "variant": cfg["label_variant"],
        "divided_fix": div_report,
        "matched_by_method_in_scope": matched["method"].value_counts().to_dict(),
        "labeled_segments_by_region": splits.groupby("region")["labeled"].agg(["sum", "size"]).astype(int).to_dict("index"),
        "crashes_in_scope_by_year": matched.groupby("year").size().to_dict(),
    }
    write_json(report, paths.TABLES / "feature_report.json")
    print(f"features {feats.shape}, AADT missing {report['aadt_missing_rate_overall']:.1%}, "
          f"train crashes {report['label_totals']['train_count']:.0f}, eval crashes {report['label_totals']['eval_count']:.0f}, "
          f"zero-count share (train) {report['zero_share_train']:.1%}")
    print(f"labeled segments by region: {report['labeled_segments_by_region']}")


if __name__ == "__main__":
    main()
