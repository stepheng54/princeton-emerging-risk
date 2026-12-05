"""Ranking and calibration metrics (CLAUDE.md §8). No plain accuracy; ROC-AUC is not reported.

The evaluation target is binary "elevated": a segment whose evaluation-window crash density
(crashes per mile-year) is in the top `elevated_quantile` of the evaluation population, with at
least `min_eval_crashes` crashes (so one random crash on a short segment does not count). Segments
shorter than `min_length_ft` are excluded from evaluation because their densities are dominated by noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


def elevated(count: np.ndarray, exposure: np.ndarray, quantile: float, min_count: int) -> np.ndarray:
    if len(count) == 0:
        return np.zeros(0, dtype=bool)
    density = count / exposure
    thr = np.quantile(density, quantile)
    return (density >= thr) & (density > 0) & (count >= min_count)


def precision_at_k(score: np.ndarray, positive: np.ndarray, k: int) -> float:
    k = min(k, len(score))
    if k == 0:
        return float("nan")
    # stable tie-break by index keeps results deterministic
    top = np.lexsort((np.arange(len(score)), -score))[:k]
    return float(positive[top].mean())


def pr_auc(score: np.ndarray, positive: np.ndarray) -> float:
    if positive.sum() == 0 or positive.all():
        return float("nan")
    return float(average_precision_score(positive, score))


def spearman(score: np.ndarray, density: np.ndarray) -> float:
    if len(score) < 3:
        return float("nan")
    return float(spearmanr(score, density).statistic)


def calibration_table(pred_count: np.ndarray, obs_count: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed counts by predicted-count decile."""
    df = pd.DataFrame({"pred": pred_count, "obs": obs_count})
    df["bin"] = pd.qcut(df["pred"].rank(method="first"), q=min(bins, len(df)), labels=False)
    return df.groupby("bin").agg(n=("obs", "size"), pred_mean=("pred", "mean"), obs_mean=("obs", "mean")).reset_index()


def calibration_ratio(pred_count: np.ndarray, obs_count: np.ndarray) -> float:
    """Total observed / total predicted (1.0 = calibrated in aggregate)."""
    return float(obs_count.sum() / max(pred_count.sum(), 1e-9))


def summary(score: np.ndarray, positive: np.ndarray, density: np.ndarray, ks: list[int]) -> dict[str, float]:
    out = {f"p@{k}": precision_at_k(score, positive, k) for k in ks}
    out["pr_auc"] = pr_auc(score, positive)
    out["base_rate"] = float(positive.mean()) if len(positive) else float("nan")
    out["spearman"] = spearman(score, density)
    return out
