"""Labels: crash counts per segment per window. Labels are never model inputs (CLAUDE.md §6).

Exposure: AADT is missing on most local streets, so it cannot serve as a universal offset. The models
use offset = log(length in miles x years observed), i.e. they predict crash *density* (crashes per mile
per year), and AADT enters as a feature with a missing flag. The exposure-only baseline uses AADT x
length where AADT exists and functional-class-median AADT otherwise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from emerging_risk.splits.temporal import in_window


def counts(matched: pd.DataFrame, n_segments: int, window, severity_weights: dict[str, float] | None = None) -> pd.DataFrame:
    """matched: crashes joined to seg_id (columns year, severity, is_ped, is_bike, seg_id)."""
    m = in_window(matched, window)
    seg = m["seg_id"].to_numpy(dtype=int)
    out = pd.DataFrame({"seg_id": np.arange(n_segments)})
    out["count"] = np.bincount(seg, minlength=n_segments)
    out["count_ped_bike"] = np.bincount(seg, weights=(m["is_ped"] | m["is_bike"]).to_numpy(float), minlength=n_segments)
    out["count_fatal_injury"] = np.bincount(seg, weights=m["severity"].isin(["F", "I"]).to_numpy(float), minlength=n_segments)
    if severity_weights:
        w = m["severity"].map(severity_weights).fillna(1.0).to_numpy(float)
        out["count_sev_weighted"] = np.bincount(seg, weights=w, minlength=n_segments)
    return out


def exposure(length_ft: np.ndarray, n_years: int) -> np.ndarray:
    """Segment-years in mile-years; the model offset is log(exposure)."""
    return np.maximum(length_ft, 1.0) / 5280.0 * n_years


def build(matched: pd.DataFrame, length_ft: np.ndarray, windows: dict[str, tuple[list[int], list[int]]], severity_weights=None) -> pd.DataFrame:
    """windows: name -> (window, observed_years). Returns one row per segment with
    <name>_count, <name>_years, <name>_exposure, ... for each window."""
    n = len(length_ft)
    out = pd.DataFrame({"seg_id": np.arange(n)})
    for name, (window, years) in windows.items():
        c = counts(matched[matched["year"].isin(years)], n, window, severity_weights)
        for col in c.columns.drop("seg_id"):
            out[f"{name}_{col}"] = c[col].to_numpy()
        out[f"{name}_years"] = len(years)
        out[f"{name}_exposure"] = exposure(length_ft, len(years))
    return out
