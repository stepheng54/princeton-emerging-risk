"""Gradient-boosting baseline (CLAUDE.md §7.4.3): LightGBM, Poisson objective, log-exposure offset.

Same labels, same split, same zero handling as the GNN (a count likelihood with the same offset),
plus hand-computed network features so the comparison is not against a graph-blind strawman.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np


def fit(X: np.ndarray, y: np.ndarray, log_exposure: np.ndarray, fit_mask: np.ndarray, val_mask: np.ndarray, cfg: dict, seed: int = 0) -> lgb.Booster:
    p = cfg["models"]["gbm"]
    params = {
        "objective": p["objective"],
        "num_leaves": p["num_leaves"],
        "learning_rate": p["learning_rate"],
        "min_child_samples": p["min_child_samples"],
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "seed": seed,
        "deterministic": True,
        "num_threads": 4,
        "verbose": -1,
    }
    dfit = lgb.Dataset(X[fit_mask], y[fit_mask], init_score=log_exposure[fit_mask], free_raw_data=False)
    dval = lgb.Dataset(X[val_mask], y[val_mask], init_score=log_exposure[val_mask], reference=dfit)
    return lgb.train(
        params,
        dfit,
        num_boost_round=p["n_estimators"],
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)],
    )


def predict_rate(model: lgb.Booster, X: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Crashes per mile-year (the offset is excluded from raw scores, so exp(raw) is the rate)."""
    out = np.full(len(X), np.nan)
    out[rows] = np.exp(model.predict(X[rows], raw_score=True, num_iteration=model.best_iteration))
    return out
