"""Paired model comparison on identical held-out units (CLAUDE.md §8): bootstrap the *difference*
in a metric between two models over the same resampled blocks."""

from __future__ import annotations

import numpy as np

from emerging_risk.eval.bootstrap import block_bootstrap
from emerging_risk.eval.metrics import summary


def paired(
    score_a: np.ndarray,
    score_b: np.ndarray,
    positive: np.ndarray,
    density: np.ndarray,
    blocks: np.ndarray,
    ks: list[int],
    n: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    def stat(idx):
        a = summary(score_a[idx], positive[idx], density[idx], ks)
        b = summary(score_b[idx], positive[idx], density[idx], ks)
        return {k: a[k] - b[k] for k in a if k != "base_rate"}

    res = block_bootstrap(blocks, stat, n=n, seed=seed)
    for v in res.values():
        v["ci_excludes_zero"] = bool(v["lo"] > 0 or v["hi"] < 0)
    return res
