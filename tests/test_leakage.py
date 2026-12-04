"""Leakage tests (CLAUDE.md §6, §11 step 2). These must pass before any result is reported."""

import numpy as np
import pandas as pd
import pytest

from emerging_risk.eval import backtest
from emerging_risk.features.preprocess import Preprocessor
from emerging_risk.features.segment import BASE_FEATURES
from emerging_risk.splits import spatial, temporal


def test_no_princeton_nodes_in_training(inputs):
    train = (inputs.region == spatial.TRAIN).to_numpy()
    assert not (inputs.muni[train] == "PRINCETON").any()
    assert (inputs.region[inputs.muni == "PRINCETON"] == spatial.TEST).all()


def test_buffer_ring_excluded_from_training(inputs):
    test_ids = np.flatnonzero((inputs.region == spatial.TEST).to_numpy())
    e = inputs.edges
    nbrs = set(e.loc[e["src"].isin(test_ids), "dst"]) | set(e.loc[e["dst"].isin(test_ids), "src"])
    nbrs -= set(test_ids)
    assert nbrs, "fixture should have segments adjacent to Princeton"
    assert (inputs.region.iloc[list(nbrs)] == spatial.BUFFER).all()


def test_fold_masks_hold_out_municipality(inputs):
    for held in spatial.backtest_folds(inputs.muni, inputs.region):
        tr, ev = spatial.fold_masks(inputs.muni, inputs.region, inputs.edges, held, 1)
        assert not (inputs.muni[tr] == held).any()
        assert not (inputs.region[tr] != spatial.TRAIN).any()
        assert (inputs.muni[ev] == held).all()


def test_no_post_2015_crashes_in_training_labels():
    temporal.assert_train_only(pd.Series([2001, 2010, 2015]), [2001, 2015])
    with pytest.raises(AssertionError):
        temporal.assert_train_only(pd.Series([2014, 2016]), [2001, 2015])
    with pytest.raises(AssertionError):
        temporal.assert_feature_years([2009, 2016], [2001, 2015])


def test_train_labels_only_count_train_years(inputs):
    lab = inputs.labels
    assert lab["train_years"].iloc[0] == 15
    assert lab["eval_years"].iloc[0] == 7  # 2016-2023 without 2019


def test_scalers_and_imputers_fit_on_training_only(inputs):
    train = (inputs.region == spatial.TRAIN).to_numpy()
    p1 = Preprocessor(BASE_FEATURES).fit(inputs.features[train])
    changed = inputs.features.copy()
    changed.loc[~train, "aadt"] = 1e9
    changed.loc[~train, "log_length"] = 99.0
    p2 = Preprocessor(BASE_FEATURES).fit(changed[train])
    assert p1.mean == p2.mean and p1.std == p2.std and p1.aadt_median_by_fsys == p2.aadt_median_by_fsys


def test_crash_history_not_in_feature_matrix():
    bad = [c for c in BASE_FEATURES if any(t in c for t in ("count", "crash", "train_", "eval_", "hist"))]
    assert not bad


@pytest.mark.parametrize("model", ["gbm", "gnn"])
def test_heldout_labels_do_not_change_heldout_scores(inputs, cfg, model):
    """Perturb the labels of the held-out municipality: its scores must not change."""
    held = spatial.backtest_folds(inputs.muni, inputs.region)[0]
    tr, ev = spatial.fold_masks(inputs.muni, inputs.region, inputs.edges, held, 1)
    view = (inputs.region != spatial.TEST).to_numpy()
    a = backtest._fit_predict(inputs, cfg, tr, ev, view, seed=0, models=(model,))[model]
    lab2 = inputs.labels.copy()
    lab2.loc[~tr, "train_count"] = lab2.loc[~tr, "train_count"] + 50
    lab2.loc[:, "eval_count"] = 0
    inp2 = backtest.Inputs(inputs.segments, inputs.edges, inputs.features, lab2, inputs.muni, inputs.region)
    b = backtest._fit_predict(inp2, cfg, tr, ev, view, seed=0, models=(model,))[model]
    np.testing.assert_allclose(a[ev], b[ev], rtol=1e-5)


@pytest.mark.parametrize("model", ["gbm", "gnn"])
def test_out_of_scope_labels_do_not_change_scores(inputs, cfg, model):
    """Label scope (config label_scope): segments outside it must never enter a loss, so changing
    their labels must leave every score unchanged."""
    held = spatial.backtest_folds(inputs.muni, inputs.region)[0]
    tr, ev = spatial.fold_masks(inputs.muni, inputs.region, inputs.edges, held, 1)
    view = (inputs.region != spatial.TEST).to_numpy()
    labeled = np.arange(len(inputs.region)) % 3 != 0
    inp1 = backtest.Inputs(inputs.segments, inputs.edges, inputs.features, inputs.labels, inputs.muni, inputs.region, labeled)
    a = backtest._fit_predict(inp1, cfg, tr, ev, view, seed=0, models=(model,))[model]
    lab2 = inputs.labels.copy()
    lab2.loc[~labeled, "train_count"] = lab2.loc[~labeled, "train_count"] + 50
    inp2 = backtest.Inputs(inputs.segments, inputs.edges, inputs.features, lab2, inputs.muni, inputs.region, labeled)
    b = backtest._fit_predict(inp2, cfg, tr, ev, view, seed=0, models=(model,))[model]
    np.testing.assert_allclose(a[ev], b[ev], rtol=1e-5)
