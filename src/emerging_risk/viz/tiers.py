"""Three-tier Princeton screening layer (CLAUDE.md §9.1).

  confirmed  - high structural score AND high known history (agrees with what is already known)
  emerging   - high structural score, low known history: "candidate needing field verification"
  low        - everything else (low structural score)
  not_rated  - segments shorter than eval.min_length_ft (crash density on short stubs is noise), and
               segments outside the label scope (municipal streets, ramps: their pre-2020 crashes are
               mostly unlocated, so neither history nor the backtest is reliable there).
               The backtest never validated the method on them, so they get no tier.

"High score" = within Princeton's top (1 - high_score_quantile) by ensemble-mean predicted density.
Confidence = share of ensemble models (seeds) that independently place the segment in that top group:
  high   >= confident_share,   medium >= 0.5,   low otherwise.
Known history = all matched crashes 2001-2023 on the segment.
Wording follows CLAUDE.md §3.6: "elevated structural risk", never "dangerous".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EMERGING_NOTE = "Candidate needing field verification. Shares characteristics with locations that later saw elevated crashes."
CONFIRMED_NOTE = "Elevated structural risk and an existing crash history."
LOW_NOTE = "No elevated structural risk flagged."
NOT_RATED_NOTE = "Not rated: segment too short for a reliable crash-density estimate."
OUT_OF_SCOPE_NOTE = "Not rated: local street or ramp, outside the analysis scope (historical crash locations incomplete)."


def assign(pred: pd.DataFrame, history: pd.Series, cfg: dict, model: str = "gnn", length_ft: pd.Series | None = None,
           labeled: pd.Series | None = None) -> pd.DataFrame:
    """pred: seg_id, model, seed, rate (Princeton rows). history: total known crashes by seg_id.
    length_ft (by seg_id): segments shorter than eval.min_length_ft are returned as 'not_rated'.
    labeled (bool by seg_id): segments outside the label scope are returned as 'not_rated'.
    Score quantiles are taken over rated segments only."""
    t = cfg["tiers"]
    p = pred[pred["model"] == model].pivot_table(index="seg_id", columns="seed", values="rate")
    excluded: dict[int, str] = {}
    if labeled is not None:
        for i in p.index[~labeled.reindex(p.index).fillna(False).to_numpy(bool)]:
            excluded[i] = OUT_OF_SCOPE_NOTE
    if length_ft is not None:
        for i in p.index[length_ft.reindex(p.index).to_numpy() < cfg["eval"]["min_length_ft"]]:
            excluded.setdefault(i, NOT_RATED_NOTE)
    short = pd.Index(list(excluded))
    p = p.drop(index=short)
    q = t["high_score_quantile"]
    in_top = p.ge(p.quantile(q, axis=0), axis=1)  # per seed: in that seed's top group?
    out = pd.DataFrame(index=p.index)
    out["score"] = p.mean(axis=1)
    out["score_lo"] = p.min(axis=1)
    out["score_hi"] = p.max(axis=1)
    out["score_pct"] = out["score"].rank(pct=True)
    out["top_share"] = in_top.mean(axis=1)
    out["high_score"] = out["score"] >= out["score"].quantile(q)
    out["history"] = history.reindex(out.index).fillna(0).astype(int)
    high_hist = out["history"] >= t["high_history_min"]
    out["tier"] = np.where(out["high_score"] & high_hist, "confirmed", np.where(out["high_score"], "emerging", "low"))
    share = np.where(out["high_score"], out["top_share"], 1 - out["top_share"])
    out["confidence"] = np.where(share >= t["confident_share"], "high", np.where(share >= 0.5, "medium", "low"))
    out["note"] = out["tier"].map({"confirmed": CONFIRMED_NOTE, "emerging": EMERGING_NOTE, "low": LOW_NOTE})
    out["n_models"] = p.shape[1]
    if len(short):
        nr = pd.DataFrame(index=short)
        nr["tier"], nr["confidence"] = "not_rated", "n/a"
        nr["note"] = [excluded[i] for i in short]
        nr["history"] = history.reindex(short).fillna(0).astype(int)
        nr["n_models"] = p.shape[1]
        out = pd.concat([out, nr])
    out.index.name = "seg_id"
    return out.reset_index()
