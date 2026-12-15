"""Count likelihoods against scipy, and smoke tests for model fitting and tiers/export."""

import sqlite3

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

from emerging_risk.eval import backtest
from emerging_risk.models import heads
from emerging_risk.splits import spatial
from emerging_risk.viz import export, tiers


def test_poisson_nll_matches_scipy():
    y = torch.tensor([0.0, 1.0, 4.0])
    mu = torch.tensor([0.5, 1.5, 3.0])
    ref = -stats.poisson.logpmf(y.numpy(), mu.numpy()).mean()
    assert heads.poisson_nll(torch.log(mu), y).item() == pytest.approx(ref, rel=1e-5)


def test_nb_nll_matches_scipy():
    y = torch.tensor([0.0, 2.0, 7.0])
    mu, theta = torch.tensor([0.4, 2.0, 5.0]), torch.tensor(1.7)
    p = theta / (theta + mu)
    ref = -stats.nbinom.logpmf(y.numpy(), theta.numpy(), p.numpy()).mean()
    assert heads.nb_nll(torch.log(mu), torch.log(theta), y).item() == pytest.approx(ref, rel=1e-5)


def test_zip_nll_matches_formula():
    y = torch.tensor([0.0, 0.0, 3.0])
    mu = torch.tensor([0.5, 2.0, 2.5])
    pi = torch.tensor([0.3, 0.6, 0.2])
    ll0 = np.log(pi.numpy() + (1 - pi.numpy()) * np.exp(-mu.numpy()))
    llp = np.log(1 - pi.numpy()) + stats.poisson.logpmf(y.numpy(), mu.numpy())
    ref = -np.where(y.numpy() == 0, ll0, llp).mean()
    got = heads.zip_nll(torch.log(mu), torch.logit(pi), y).item()
    assert got == pytest.approx(ref, rel=1e-5)


def test_expected_rate_zip():
    out = torch.tensor([[np.log(2.0), 0.0]])
    assert heads.expected_rate("zip", out).item() == pytest.approx(1.0)


def test_all_models_score_heldout_rows(inputs, cfg):
    held = spatial.backtest_folds(inputs.muni, inputs.region)[0]
    tr, ev = spatial.fold_masks(inputs.muni, inputs.region, inputs.edges, held, 1)
    view = (inputs.region != spatial.TEST).to_numpy()
    out = backtest._fit_predict(inputs, cfg, tr, ev, view, seed=0)
    for name, r in out.items():
        assert np.isfinite(r[ev]).all(), name
        assert np.isnan(r[~ev]).all(), name
        assert (r[ev] >= 0).all(), name


def test_end_to_end_eval_and_tiers(inputs, cfg, tmp_path):
    from emerging_risk.eval.bootstrap import grid_blocks

    pr = backtest.princeton_scores(inputs, cfg, [0, 1], models=("gbm", "persistence"), log=lambda *_: None)
    blocks = grid_blocks(inputs.segments.geometry.values, 2000)
    m, _ = backtest.evaluate(pr, inputs, cfg, "princeton", blocks)
    assert {"p@10", "pr_auc"} <= set(m["metric"])
    t = tiers.assign(pr, inputs.labels.set_index("seg_id")["hist_count"], cfg, model="gbm")
    assert set(t["tier"]) <= {"confirmed", "emerging", "low"}
    L = inputs.features.set_index("seg_id")["length_ft"].copy()
    short_ids = sorted(pr["seg_id"].unique())[:3]
    L.loc[short_ids] = 50.0
    t2 = tiers.assign(pr, inputs.labels.set_index("seg_id")["hist_count"], cfg | {"eval": cfg["eval"] | {"min_length_ft": 100}}, model="gbm", length_ft=L)
    assert (t2.set_index("seg_id").loc[short_ids, "tier"] == "not_rated").all()
    assert len(t2) == len(t)
    ids = sorted(pr["seg_id"].unique())
    lab = pd.Series(True, index=inputs.labels["seg_id"])
    lab.loc[ids[-4:]] = False
    t3 = tiers.assign(pr, inputs.labels.set_index("seg_id")["hist_count"], cfg, model="gbm", labeled=lab).set_index("seg_id")
    assert (t3.loc[ids[-4:], "tier"] == "not_rated").all()
    assert (t3.loc[ids[-4:], "note"] == tiers.OUT_OF_SCOPE_NOTE).all()
    assert len(t3) == len(t)
    assert t["n_models"].iloc[0] == 2
    gdf = gpd.GeoDataFrame(inputs.segments[["seg_id", "geometry"]].merge(t, on="seg_id"), crs=inputs.segments.crs)
    p = export.write_gpkg(gdf, tmp_path / "x.gpkg")
    with sqlite3.connect(p) as con:
        (n,) = con.execute("SELECT COUNT(*) FROM layer_styles WHERE useAsDefault = 1").fetchone()
    assert n == 1
    assert gpd.read_file(p).shape[0] == len(gdf)


def test_posthoc_outcome_rows(inputs, cfg):
    """Post hoc subsets use 'positive = >= 2 eval crashes' among segments with <= k train crashes."""
    from emerging_risk.eval.bootstrap import grid_blocks

    pr = backtest.princeton_scores(inputs, cfg, [0], models=("persistence", "exposure_only"), log=lambda *_: None)
    blocks = grid_blocks(inputs.segments.geometry.values, 2000)
    m, _ = backtest.evaluate(pr, inputs, cfg, "princeton", blocks)
    pre = m[m["outcome"] == "posthoc_ge2_eval_crashes"]
    assert set(pre["subset"]) <= set(cfg["eval"]["posthoc"]["subsets"])
    lab = inputs.labels.set_index("seg_id").loc[sorted(pr["seg_id"].unique())]
    for name, hmax in cfg["eval"]["posthoc"]["subsets"].items():
        sub = lab[lab["train_count"] <= hmax]
        rows = pre[(pre["subset"] == name) & (pre["metric"] == "pr_auc")]
        if len(sub):
            assert (rows["n_segments"] == len(sub)).all()
            assert (rows["n_elevated"] == int((sub["eval_count"] >= 2).sum())).all()


def test_local_street_layer_counts_only_window_and_region(grid):
    from emerging_risk.viz import descriptive

    seg = grid.segments.copy()
    seg["region"] = np.where(seg["seg_id"] < 10, "test", "train")
    seg["route_subtype"] = 7
    crashes = pd.DataFrame({"crash_id": ["a", "b", "c", "d"], "year": [2021, 2019, 2022, 2023], "severity": ["I", "P", "P", "P"]})
    m = pd.DataFrame({"crash_id": ["a", "b", "c", "d"], "seg_id": [1, 1, 1, 15], "method": ["lrs", "lrs", "text_name", "lrs"]})
    out = descriptive.local_street_counts(seg, m, crashes, "test", (2020, 2023), [7]).set_index("seg_id")
    assert len(out) == 10
    assert out.loc[1, "recorded_crashes"] == 2  # 2019 excluded; seg 15 not in region
    assert out.loc[1, "recorded_injury_or_fatal"] == 1 and out.loc[1, "placed_from_text"] == 1
    assert out.loc[1, "count_class"] == "2-3" and out.loc[2, "count_class"] == "0"
