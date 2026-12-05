"""Temporal backtest (CLAUDE.md §6, §8): the core evidence for the "emerging risk" claim.

Protocol
  * Labels for fitting: 2001-2015 crash counts. Features: structural only, AADT averaged 2009-2015.
  * Mercer backtest (primary): leave-one-municipality-out over non-Princeton municipalities. For each
    fold the model is fit on the other municipalities (minus a buffer ring around the held-out one and
    minus Princeton + its buffer), early-stopped on two further held-out municipalities, then scores the
    held-out municipality. Scores are compared with that municipality's 2016-2023 crashes.
  * Princeton (secondary, small-N): models fit on all training municipalities score Princeton, compared
    with Princeton's 2016-2023 crashes. Repeated over `ensemble_seeds` for the confidence band.
  * Question asked of both: among segments with low 2001-2015 history, do high-scoring ones turn out
    "elevated" in 2016-2023 more often than low-scoring ones, and more than the baselines?
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from emerging_risk.eval import bootstrap, compare, metrics
from emerging_risk.features import network
from emerging_risk.features.preprocess import Preprocessor
from emerging_risk.features.segment import BASE_FEATURES
from emerging_risk.models import gbm, naive
from emerging_risk.models import train as gnn_train
from emerging_risk.splits import spatial

MODELS = ("gnn", "mlp", "gbm", "persistence", "exposure_only")


@dataclass
class Inputs:
    segments: object       # GeoDataFrame, row i has seg_id i
    edges: pd.DataFrame
    features: pd.DataFrame  # from features.segment.build
    labels: pd.DataFrame    # from splits.labels.build (train_*, eval_* columns)
    muni: pd.Series
    region: pd.Series
    labeled: np.ndarray | None = None  # label scope (config label_scope); None = every segment

    def __post_init__(self):
        if self.labeled is None:
            self.labeled = np.ones(len(self.region), bool)
        self.labeled = np.asarray(self.labeled, bool)


def _fit_predict(inp: Inputs, cfg: dict, train_mask: np.ndarray, score_rows: np.ndarray, view: np.ndarray, seed: int, models=MODELS) -> dict[str, np.ndarray]:
    fit_mask, val_mask = spatial.inner_validation(inp.muni, train_mask, cfg["splits"]["n_inner_val_munis"], seed)
    pre = Preprocessor(BASE_FEATURES).fit(inp.features[fit_mask])
    X = pre.transform(inp.features)
    y = inp.labels["train_count"].to_numpy(float)
    log_e = np.log(inp.labels["train_exposure"].to_numpy(float))
    out: dict[str, np.ndarray] = {}
    lab = inp.labeled  # loss only on in-scope segments; all segments remain graph structure

    if "gnn" in models:
        m, _ = gnn_train.fit(X, y, log_e, inp.edges, fit_mask, val_mask, cfg, seed=seed, labeled=lab)
        out["gnn"] = gnn_train.predict_rate(m, X, inp.edges, view)
    if "mlp" in models:
        m, _ = gnn_train.fit(X, y, log_e, inp.edges, fit_mask, val_mask, cfg, layers=0, seed=seed, labeled=lab)
        out["mlp"] = gnn_train.predict_rate(m, X, inp.edges, view)
    if "gbm" in models:
        fsys = inp.features["f_system"].to_numpy(float)
        # Network features. Training rows: neighbor features on the training graph, betweenness on the
        # Princeton-free view (cached; it contains no labels). Scored rows: computed on the scoring view.
        no_test = (inp.region != spatial.TEST).to_numpy() & (inp.region != spatial.OUTSIDE).to_numpy()
        cseed = cfg["seed"]
        net_tr = network.build(X, BASE_FEATURES, inp.segments, inp.edges, fsys, train_mask, seed=cseed, centrality_view=no_test)
        net_sc = network.build(X, BASE_FEATURES, inp.segments, inp.edges, fsys, view, seed=cseed)
        net = net_tr.where(np.repeat(train_mask[:, None], net_tr.shape[1], axis=1), net_sc)
        Xg = np.hstack([X, net.to_numpy(np.float32)])
        b = gbm.fit(Xg, y, log_e, fit_mask & lab, val_mask & lab, cfg, seed=seed)
        out["gbm"] = gbm.predict_rate(b, Xg, score_rows)
    if "persistence" in models:
        out["persistence"] = naive.persistence(y, inp.labels["train_exposure"].to_numpy(float))
    if "exposure_only" in models:
        out["exposure_only"] = naive.exposure_only(pre.imputed_aadt(inp.features))
    for k in out:
        out[k] = np.where(score_rows, out[k], np.nan)
    return out


def mercer_backtest(inp: Inputs, cfg: dict, seed: int = 0, models=MODELS, log=print) -> pd.DataFrame:
    """Cross-fitted (leave-one-municipality-out) scores for every non-Princeton training segment."""
    folds = spatial.backtest_folds(inp.muni, inp.region)
    view = (inp.region != spatial.TEST).to_numpy() & (inp.region != spatial.OUTSIDE).to_numpy()
    rows = []
    for held in folds:
        t0 = time.time()
        train_mask, eval_mask = spatial.fold_masks(inp.muni, inp.region, inp.edges, held, cfg["splits"]["fold_buffer_hops"])
        eval_mask = eval_mask & (inp.region != spatial.TEST).to_numpy()
        preds = _fit_predict(inp, cfg, train_mask, eval_mask, view, seed, models)
        idx = np.flatnonzero(eval_mask)
        for name, r in preds.items():
            rows.append(pd.DataFrame({"seg_id": idx, "model": name, "rate": r[idx], "fold": held, "seed": seed}))
        log(f"  fold {held:<20} train={train_mask.sum():>6} eval={eval_mask.sum():>5}  {time.time() - t0:.0f}s")
    return pd.concat(rows, ignore_index=True)


def princeton_scores(inp: Inputs, cfg: dict, seeds: list[int], models=MODELS, log=print) -> pd.DataFrame:
    train_mask = (inp.region == spatial.TRAIN).to_numpy()
    test_mask = (inp.region == spatial.TEST).to_numpy()
    view = (inp.region != spatial.OUTSIDE).to_numpy()
    rows = []
    for s in seeds:
        t0 = time.time()
        preds = _fit_predict(inp, cfg, train_mask, test_mask, view, s, models)
        idx = np.flatnonzero(test_mask)
        for name, r in preds.items():
            rows.append(pd.DataFrame({"seg_id": idx, "model": name, "rate": r[idx], "fold": "princeton", "seed": s}))
        log(f"  princeton seed {s}  {time.time() - t0:.0f}s")
    return pd.concat(rows, ignore_index=True)


def evaluate(pred: pd.DataFrame, inp: Inputs, cfg: dict, population: str, blocks: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics (with blocked-bootstrap CIs) for each model on the full population and its
    low-history subset, plus paired differences GNN-vs-others. Seeds are averaged first."""
    e = cfg["eval"]
    p = pred.groupby(["seg_id", "model"])["rate"].mean().unstack("model")
    p = p[inp.labeled[p.index.to_numpy()]]  # evaluate in-scope segments only
    lab = inp.labels.set_index("seg_id").loc[p.index]
    length = inp.features.set_index("seg_id").loc[p.index, "length_ft"].to_numpy()
    ok = length >= e["min_length_ft"]
    p, lab, blk = p[ok], lab[ok], blocks[p.index.to_numpy()][ok]
    count = lab["eval_count"].to_numpy(float)
    expo = lab["eval_exposure"].to_numpy(float)
    pos = metrics.elevated(count, expo, e["elevated_quantile"], e["min_eval_crashes"])
    dens = count / expo
    low = lab["train_count"].to_numpy() <= e["low_history_max"]
    b = e["bootstrap"]

    rows, diffs = [], []
    hist_train = lab["train_count"].to_numpy()
    any2 = count >= e.get("posthoc", {}).get("outcome_min_eval_crashes", 2)
    # (subset name, rows, positives, outcome name). The post hoc rows use their own outcome.
    plan = [("all", np.ones(len(p), bool), pos, "elevated"), ("low_history", low, pos, "elevated")]
    for name, hmax in e.get("posthoc", {}).get("subsets", {}).items():
        plan.append((name, hist_train <= hmax, any2, "posthoc_ge2_eval_crashes"))
    for subset_name, m, pos, outcome in plan:
        if not m.any():
            continue
        for model in p.columns:
            s = p[model].to_numpy()[m]

            def stat(idx, s=s, m=m):
                return metrics.summary(s[idx], pos[m][idx], dens[m][idx], e["k"])

            res = bootstrap.block_bootstrap(blk[m], stat, n=b["n"], seed=b["seed"])
            pred_count = p[model].to_numpy()[m] * expo[m]
            for metric, v in res.items():
                rows.append({"population": population, "subset": subset_name, "outcome": outcome, "model": model, "metric": metric, **v,
                             "n_segments": int(m.sum()), "n_elevated": int(pos[m].sum())})
            if model not in ("persistence", "exposure_only"):
                rows.append({"population": population, "subset": subset_name, "outcome": outcome, "model": model, "metric": "calibration_obs_over_pred",
                             "point": metrics.calibration_ratio(pred_count, count[m]), "lo": np.nan, "hi": np.nan,
                             "n_segments": int(m.sum()), "n_elevated": int(pos[m].sum())})
        if "gnn" in p.columns:
            for other in [c for c in p.columns if c != "gnn"]:
                d = compare.paired(p["gnn"].to_numpy()[m], p[other].to_numpy()[m], pos[m], dens[m], blk[m], e["k"], b["n"], b["seed"])
                for metric, v in d.items():
                    diffs.append({"population": population, "subset": subset_name, "outcome": outcome, "comparison": f"gnn - {other}", "metric": metric, **v,
                                  "n_segments": int(m.sum()), "n_positive": int(pos[m].sum())})
    return pd.DataFrame(rows), pd.DataFrame(diffs)
