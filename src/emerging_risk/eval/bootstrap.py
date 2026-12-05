"""Spatially blocked bootstrap CIs (CLAUDE.md §8).

Neighboring segments are correlated, so resampling individual segments understates uncertainty.
Blocks are square grid cells (default 1 mile): whole cells are resampled with replacement. Municipality
blocks are also supported but Mercer has only ~11 of them, which gives very coarse intervals.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely


def grid_blocks(geometry, cell_ft: float) -> np.ndarray:
    mid = shapely.get_coordinates(shapely.line_interpolate_point(geometry, 0.5, normalized=True))
    ij = np.floor(mid / cell_ft).astype(np.int64)
    _, labels = np.unique(ij, axis=0, return_inverse=True)
    return labels.ravel()


def block_bootstrap(
    blocks: np.ndarray,
    stat: Callable[[np.ndarray], dict[str, float]],
    n: int = 1000,
    seed: int = 7,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """stat(idx) -> dict of metric values computed on rows idx. Returns point, lo, hi per metric."""
    rng = np.random.default_rng(seed)
    if len(blocks) == 0:
        empty = stat(np.arange(0))
        return {k: {"point": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_blocks": 0} for k in empty}
    uniq = np.unique(blocks)
    members = {b: np.flatnonzero(blocks == b) for b in uniq}
    point = stat(np.arange(len(blocks)))
    draws: dict[str, list[float]] = {k: [] for k in point}
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[b] for b in pick])
        for k, v in stat(idx).items():
            draws[k].append(v)
    out = {}
    for k, v in point.items():
        arr = np.asarray(draws[k], dtype=float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [alpha / 2, 1 - alpha / 2]) if len(arr) else (np.nan, np.nan))
        out[k] = {"point": float(v), "lo": float(lo), "hi": float(hi), "n_blocks": len(uniq)}
    return out
