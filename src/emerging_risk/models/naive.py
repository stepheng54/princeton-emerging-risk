"""Naive baselines (CLAUDE.md §7.4.4).

* persistence: a segment's own training-window crash density. Strong overall, but by construction it
  cannot rank segments with zero history, which is exactly where the "emerging risk" claim lives.
* exposure_only: traffic per mile (AADT, imputed by functional class where missing). Tests whether a
  model beats "busy roads have more crashes".
"""

from __future__ import annotations

import numpy as np


def persistence(train_count: np.ndarray, train_exposure: np.ndarray) -> np.ndarray:
    return train_count / train_exposure


def exposure_only(aadt_imputed: np.ndarray) -> np.ndarray:
    return aadt_imputed.astype(float)
