"""Imputation and scaling, fit on training rows only (CLAUDE.md §6).

AADT is missing on most local streets. It is never filled with zero: it is imputed with the median
AADT of training segments in the same functional class (global training median as fallback), and the
`aadt_missing` flag stays in the feature set so the model can tell imputed from measured.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BINARY_PREFIXES = ("fsys_", "subtype_", "is_", "dead_end", "aadt_missing")


@dataclass
class Preprocessor:
    columns: list[str]
    aadt_median_by_fsys: dict[str, float] = field(default_factory=dict)
    aadt_median: float = float("nan")
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        fill = df["f_system"].map(lambda k: self.aadt_median_by_fsys.get(str(int(k)), np.nan) if pd.notna(k) else np.nan)
        aadt = df["aadt"].fillna(fill).fillna(self.aadt_median)
        df["aadt_log"] = np.log1p(aadt)
        return df

    def fit(self, df: pd.DataFrame) -> Preprocessor:
        if df.empty:
            raise ValueError("cannot fit preprocessor on zero training rows")
        meas = df[df["aadt"].notna()]
        self.aadt_median = float(meas["aadt"].median()) if len(meas) else 1000.0
        self.aadt_median_by_fsys = {
            str(int(k)): float(v) for k, v in meas.groupby("f_system")["aadt"].median().items() if pd.notna(k)
        }
        d = self._impute(df)
        for c in self.columns:
            if c.startswith(BINARY_PREFIXES):
                continue
            self.mean[c] = float(d[c].mean())
            self.std[c] = float(d[c].std() or 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        d = self._impute(df)
        out = np.empty((len(d), len(self.columns)), dtype=np.float32)
        for i, c in enumerate(self.columns):
            v = d[c].to_numpy(dtype=np.float64)
            if c in self.mean:
                v = (v - self.mean[c]) / self.std[c]
            out[:, i] = v
        if not np.isfinite(out).all():
            bad = [c for i, c in enumerate(self.columns) if not np.isfinite(out[:, i]).all()]
            raise ValueError(f"non-finite values after preprocessing in {bad}")
        return out

    def imputed_aadt(self, df: pd.DataFrame) -> np.ndarray:
        return np.expm1(self._impute(df)["aadt_log"].to_numpy())

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)
