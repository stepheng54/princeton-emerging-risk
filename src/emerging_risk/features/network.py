"""Hand-computed network features for the non-graph baseline (CLAUDE.md §7.4.3).

These give gradient boosting the same neighborhood information a 2-layer GNN could see (1- and
2-hop neighbor means of the base features) plus classic centrality, so any GNN advantage has to come
from *learned* relational structure, not from the baseline being blind to the network.

All quantities are computed on a "graph view" (a set of segments + the edges among them): the
training view excludes Princeton and its buffer, so no Princeton geometry reaches training rows.
"""

from __future__ import annotations

import hashlib

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
from scipy.spatial import cKDTree


def _norm_adj(edges: pd.DataFrame, n: int, keep: np.ndarray) -> sp.csr_matrix:
    m = keep[edges["src"].to_numpy()] & keep[edges["dst"].to_numpy()]
    s, d = edges["src"].to_numpy()[m], edges["dst"].to_numpy()[m]
    a = sp.coo_matrix((np.ones(2 * len(s)), (np.r_[s, d], np.r_[d, s])), shape=(n, n)).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    return sp.diags(inv) @ a


def neighbor_means(X: np.ndarray, cols: list[str], edges: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    """1-hop and 2-hop neighbor means of each column. X rows are indexed by seg_id."""
    A = _norm_adj(edges, len(X), keep)
    h1 = A @ X
    h2 = A @ h1
    out = {}
    for i, c in enumerate(cols):
        out[f"nb1_{c}"] = h1[:, i]
        out[f"nb2_{c}"] = h2[:, i]
    return pd.DataFrame(out)


_CENTRALITY_CACHE: dict[tuple, np.ndarray] = {}


def centrality(segments: pd.DataFrame, keep: np.ndarray, k: int = 300, seed: int = 0) -> np.ndarray:
    """Approximate length-weighted edge betweenness on the primal (intersection) graph.
    Cached per (view, k, seed): it is the only slow network feature (~1 min per view at k=300)."""
    key = (hashlib.sha1(np.packbits(keep).tobytes()).hexdigest(), len(segments), k, seed)
    if key not in _CENTRALITY_CACHE:
        _CENTRALITY_CACHE[key] = _centrality(segments, keep, k, seed)
    return _CENTRALITY_CACHE[key].copy()


def _centrality(segments: pd.DataFrame, keep: np.ndarray, k: int, seed: int) -> np.ndarray:
    s = segments[keep]
    G = nx.Graph()
    for u, v, sid, L in zip(s["node_u"], s["node_v"], s["seg_id"], s["length_ft"]):
        if u == v:
            continue
        if G.has_edge(u, v) and G[u][v]["length"] <= L:
            G[u][v]["segs"].append(sid)
            continue
        prev = G[u][v]["segs"] if G.has_edge(u, v) else []
        G.add_edge(u, v, length=float(L), segs=prev + [sid])
    k = min(k, G.number_of_nodes())
    eb = nx.edge_betweenness_centrality(G, k=k, weight="length", normalized=True, seed=seed)
    out = np.full(len(segments), np.nan)
    for (u, v), val in eb.items():
        for sid in G[u][v]["segs"]:
            out[sid] = val
    out[keep & np.isnan(out)] = 0.0
    return out


def dist_to_major(segments, f_system: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Euclidean distance (ft) from each segment midpoint to the nearest major intersection in the view:
    a node with >= 3 segment ends touching at least one functional class 1-3 segment."""
    s = segments[keep]
    fs = f_system[keep]
    ends = pd.DataFrame({"node": np.r_[s["node_u"], s["node_v"]], "major": np.r_[fs <= 3, fs <= 3]})
    g = ends.groupby("node").agg(n=("major", "size"), major=("major", "any"))
    major_nodes = set(g.index[(g["n"] >= 3) & g["major"]])
    geom = s.geometry.values
    xy = np.vstack([shapely.get_coordinates(shapely.get_point(geom, 0)), shapely.get_coordinates(shapely.get_point(geom, -1))])
    node = np.r_[s["node_u"], s["node_v"]]
    pts = xy[np.isin(node, list(major_nodes))]
    mid = shapely.get_coordinates(shapely.line_interpolate_point(segments.geometry.values, 0.5, normalized=True))
    out = np.full(len(segments), np.nan)
    if len(pts):
        d, _ = cKDTree(pts).query(mid[keep])
        out[keep] = d
    return out


NETWORK_SOURCE_COLS = ["log_length", "aadt_log", "aadt_missing", "deg_max", "fsys_7", "is_ramp"]


def build(X: np.ndarray, cols: list[str], segments, edges: pd.DataFrame, f_system: np.ndarray, keep: np.ndarray,
          seed: int = 0, centrality_view: np.ndarray | None = None) -> pd.DataFrame:
    """Network features for rows in `keep`, computed on the view `keep` (other rows are NaN).
    Betweenness uses `centrality_view` (default `keep`); it must be a superset of `keep`."""
    cview = keep if centrality_view is None else centrality_view
    assert not (keep & ~cview).any(), "centrality view must contain every row in keep"
    idx = [cols.index(c) for c in NETWORK_SOURCE_COLS]
    nb = neighbor_means(X[:, idx], NETWORK_SOURCE_COLS, edges, keep)
    nb["line_degree"] = np.asarray(_norm_adj(edges, len(X), keep).astype(bool).sum(axis=1)).ravel()
    nb["betweenness_log"] = np.log1p(centrality(segments, cview, seed=seed) * 1e4)
    nb["dist_major_log"] = np.log1p(dist_to_major(segments, f_system, keep))
    nb.loc[~keep, :] = np.nan
    return nb
