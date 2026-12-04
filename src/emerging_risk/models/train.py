"""Fit/predict for the GNN (and its MLP ablation). Early stopping uses held-out *training-region*
municipalities on the training window only: never Princeton, never 2016+ (CLAUDE.md §6)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch

from emerging_risk.config import set_seed
from emerging_risk.models import heads
from emerging_risk.models.gnn import SageNet


def edge_index(edges: pd.DataFrame, keep: np.ndarray) -> torch.Tensor:
    """Undirected edge_index restricted to nodes in `keep` (others become isolated)."""
    s, d = edges["src"].to_numpy(), edges["dst"].to_numpy()
    m = keep[s] & keep[d]
    s, d = s[m], d[m]
    return torch.as_tensor(np.vstack([np.r_[s, d], np.r_[d, s]]), dtype=torch.long)


def fit(
    X: np.ndarray,
    y: np.ndarray,
    log_exposure: np.ndarray,
    edges: pd.DataFrame,
    fit_mask: np.ndarray,
    val_mask: np.ndarray,
    cfg: dict,
    layers: int | None = None,
    seed: int = 0,
    labeled: np.ndarray | None = None,
) -> tuple[SageNet, dict]:
    """fit_mask / val_mask define the graphs (structure). `labeled` restricts which of those nodes
    enter the loss (label scope); unlabeled nodes still pass messages."""
    set_seed(seed)
    if labeled is None:
        labeled = np.ones(len(y), bool)
    g = cfg["models"]["gnn"]
    model = SageNet(X.shape[1], g["hidden"], g["layers"] if layers is None else layers, g["dropout"], g["head"])
    x = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    off = torch.as_tensor(log_exposure, dtype=torch.float32)
    ei_fit = edge_index(edges, fit_mask)            # training graph: fit nodes only
    ei_val = edge_index(edges, fit_mask | val_mask)  # validation graph adds the val municipalities
    fi = torch.as_tensor(np.flatnonzero(fit_mask & labeled))
    vi = torch.as_tensor(np.flatnonzero(val_mask & labeled))

    # Start the rate bias at the training-set mean density so optimization begins sensible.
    with torch.no_grad():
        lf = fit_mask & labeled
        base = float(np.log(max(y[lf].sum(), 1.0) / np.exp(log_exposure[lf]).sum()))
        model.out[-1].bias[0] = base

    opt = torch.optim.Adam(model.parameters(), lr=g["lr"], weight_decay=g["weight_decay"])
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(g["max_epochs"]):
        model.train()
        opt.zero_grad()
        out = model(x, ei_fit)
        loss = heads.nll(g["head"], out[fi], off[fi], yt[fi], model.log_theta)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            vout = model(x, ei_val)
            vloss = float(heads.nll(g["head"], vout[vi], off[vi], yt[vi], model.log_theta))
        history.append((epoch, loss.item(), vloss))
        if vloss < best - 1e-5:
            best, best_state, bad = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= g["patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_nll": best, "epochs": len(history), "history": history}


@torch.no_grad()
def predict_rate(model: SageNet, X: np.ndarray, edges: pd.DataFrame, view: np.ndarray) -> np.ndarray:
    """Expected crashes per mile-year for every node, using only the graph view `view`."""
    model.eval()
    out = model(torch.as_tensor(X, dtype=torch.float32), edge_index(edges, view))
    rate = heads.expected_rate(model.head, out).numpy()
    rate[~view] = np.nan
    return rate
