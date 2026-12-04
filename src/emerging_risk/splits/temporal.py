"""Temporal windows (CLAUDE.md §6): train labels 2001-2015, backtest evaluation 2016-2023.

Nothing from the backtest window may reach training, feature engineering, normalization, imputation,
early stopping, or hyperparameter choice. The guards below are called by the pipeline and the tests.
"""

from __future__ import annotations

import pandas as pd


def window_years(window: list[int] | tuple[int, int], missing: list[int], available: set[int] | None = None) -> list[int]:
    """Years in the window that actually have crash data (missing years excluded from exposure)."""
    ys = [y for y in range(window[0], window[1] + 1) if y not in set(missing)]
    if available is not None:
        ys = [y for y in ys if y in available]
    return ys


def in_window(crashes: pd.DataFrame, window) -> pd.DataFrame:
    return crashes[(crashes["year"] >= window[0]) & (crashes["year"] <= window[1])]


def assert_train_only(years: pd.Series, train_window) -> None:
    bad = years[(years < train_window[0]) | (years > train_window[1])]
    if len(bad):
        raise AssertionError(f"{len(bad)} records outside the training window {train_window} reached training: years {sorted(bad.unique())[:5]}")


def assert_feature_years(aadt_years, train_window) -> None:
    if aadt_years[1] > train_window[1]:
        raise AssertionError(f"AADT feature years {aadt_years} extend past the training window {train_window}")
