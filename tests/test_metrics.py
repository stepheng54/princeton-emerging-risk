"""Evaluation metrics and bootstrap."""

import numpy as np
import pytest

from emerging_risk.eval import bootstrap, compare, metrics


def test_precision_at_k():
    s = np.array([0.9, 0.8, 0.1, 0.7])
    pos = np.array([True, False, False, True])
    assert metrics.precision_at_k(s, pos, 1) == 1.0
    assert metrics.precision_at_k(s, pos, 2) == 0.5
    assert metrics.precision_at_k(s, pos, 3) == pytest.approx(2 / 3)


def test_elevated_requires_min_count():
    count = np.array([0, 1, 1, 5, 6])
    expo = np.array([1, 0.01, 1, 1, 1.0])
    pos = metrics.elevated(count, expo, 0.5, 2)
    # segment 1 has the highest density but a single crash -> not elevated
    assert pos.tolist() == [False, False, False, True, True]


def test_block_bootstrap_ci_contains_point():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    blocks = np.repeat(np.arange(50), 10)
    res = bootstrap.block_bootstrap(blocks, lambda idx: {"mean": float(x[idx].mean())}, n=200)
    r = res["mean"]
    assert r["lo"] <= r["point"] <= r["hi"] and r["n_blocks"] == 50


def test_paired_identical_models_is_zero():
    rng = np.random.default_rng(0)
    s = rng.random(300)
    pos = rng.random(300) < 0.1
    d = compare.paired(s, s, pos, rng.random(300), np.repeat(np.arange(30), 10), [10], n=50, seed=0)
    assert d["p@10"]["point"] == 0 and d["p@10"]["lo"] == 0 and d["p@10"]["hi"] == 0
