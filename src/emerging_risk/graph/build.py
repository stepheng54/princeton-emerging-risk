"""Build the segment graph from NJDOT routes.

The NJDOT Roadway Network stores one feature per route (SRI, milepost 0..end). We split routes
into segments at intersections and build a *line graph*: one node per segment, an edge between two
segments that share an intersection (CLAUDE.md §7.1, default "segments as nodes").

What counts as an intersection (a split point on a route):
  1. a vertex shared (within `node_tolerance_ft`) with a different route, or
  2. a point where another route's end touches this route (a T-junction, even with no vertex), or
  3. the route's own ends.
Two routes that merely cross geometrically with no shared vertex are NOT connected: in the LRS
this is how grade separations (overpasses) appear. The number of such unnoded crossings is
reported in the graph stats so the assumption can be checked on the real data.

Mileposts for each segment are interpolated linearly along the route's length.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely.ops import linemerge, substring


def _cluster(coords: np.ndarray, tol: float) -> np.ndarray:
    """Label points so that points within `tol` (transitively) share a label."""
    n = len(coords)
    if n == 0:
        return np.empty(0, dtype=int)
    pairs = cKDTree(coords).query_pairs(tol, output_type="ndarray")
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, labels = connected_components(m, directed=False)
    return labels


def _explode_parts(routes: gpd.GeoDataFrame) -> pd.DataFrame:
    """One row per single LineString part, with its own interpolated milepost range."""
    rows = []
    for i, r in enumerate(routes.itertuples(index=False)):
        geom = r.geometry
        if geom.geom_type == "MultiLineString":
            geom = linemerge(geom)
        parts = list(geom.geoms) if geom.geom_type == "MultiLineString" else [geom]
        total = sum(p.length for p in parts) or 1.0
        acc = 0.0
        for p in parts:
            if p.length <= 0:
                continue
            a = r.mp_start + (r.mp_end - r.mp_start) * acc / total
            acc += p.length
            b = r.mp_start + (r.mp_end - r.mp_start) * acc / total
            rows.append((i, p, a, b))
    return pd.DataFrame(rows, columns=["route_ix", "geometry", "mp_a", "mp_b"])


def _dedupe_measures(ms: np.ndarray, length: float, min_len: float) -> list[float]:
    ms = np.unique(np.clip(ms, 0.0, length))
    kept = [0.0]
    for m in ms:
        if m - kept[-1] >= min_len:
            kept.append(float(m))
    if length - kept[-1] < min_len and len(kept) > 1:
        kept[-1] = length
    elif kept[-1] != length:
        kept.append(length)
    return kept


@dataclass
class SegmentGraph:
    segments: gpd.GeoDataFrame  # seg_id, sri, ..., node_u, node_v, geometry
    edges: pd.DataFrame  # src, dst (src < dst), undirected line-graph edges
    stats: dict


def build(routes: gpd.GeoDataFrame, tol: float = 3.0, min_len: float = 10.0, max_len: float | None = 2640.0) -> SegmentGraph:
    parts = _explode_parts(routes)
    geoms = parts["geometry"].to_numpy()
    lengths = shapely.length(geoms)

    coords, pix = shapely.get_coordinates(geoms, return_index=True)
    step = np.r_[0.0, np.hypot(*np.diff(coords, axis=0).T)]
    starts = np.r_[0, np.flatnonzero(np.diff(pix)) + 1]
    step[starts] = 0.0
    cum = np.cumsum(step)
    cum -= np.repeat(cum[starts], np.diff(np.r_[starts, len(pix)]))

    # 1. vertices shared with another part (a different route, or another part of the same route)
    labels = _cluster(coords, tol)
    vdf = pd.DataFrame({"label": labels, "part": pix})
    n_parts_at = vdf.groupby("label")["part"].nunique()
    shared = vdf["label"].map(n_parts_at).to_numpy() >= 2
    split = {i: [0.0, lengths[i]] for i in range(len(parts))}
    for p, m in zip(pix[shared], cum[shared]):
        split[p].append(m)

    # 2. T-junctions: another part's endpoint touching this part's interior
    ends_idx = np.r_[starts, np.r_[starts[1:], len(pix)] - 1]
    end_pts = shapely.points(coords[ends_idx])
    end_part = pix[ends_idx]
    tree = shapely.STRtree(geoms)
    pt_i, part_j = tree.query(end_pts, predicate="dwithin", distance=tol)
    other = end_part[pt_i] != part_j
    for i, j in zip(pt_i[other], part_j[other]):
        split[j].append(geoms[j].project(end_pts[i]))

    # 3. cut parts into segments
    rows = []
    attrs = routes.drop(columns="geometry").reset_index(drop=True)
    for p, row in parts.iterrows():
        L = lengths[p]
        ms = _dedupe_measures(np.asarray(split[p]), L, min_len) if L >= min_len else [0.0, L]
        pieces = []
        for a, b in itertools.pairwise(ms):
            n = max(1, math.ceil((b - a) / max_len)) if max_len else 1
            edges_ = np.linspace(a, b, n + 1)
            pieces += list(itertools.pairwise(edges_))
        for a, b in pieces:
            seg = substring(row.geometry, a, b)
            mp0 = row.mp_a + (row.mp_b - row.mp_a) * a / L if L else row.mp_a
            mp1 = row.mp_a + (row.mp_b - row.mp_a) * b / L if L else row.mp_b
            rows.append((row.route_ix, min(mp0, mp1), max(mp0, mp1), seg))
    seg = pd.DataFrame(rows, columns=["route_ix", "mp_start", "mp_end", "geometry"])
    seg = seg.join(attrs.drop(columns=["mp_start", "mp_end"]), on="route_ix")
    seg = gpd.GeoDataFrame(seg, geometry="geometry", crs=routes.crs)
    seg = seg[seg.geometry.geom_type == "LineString"].reset_index(drop=True)
    seg["length_ft"] = seg.length
    seg.insert(0, "seg_id", np.arange(len(seg)))

    # 4. intersections (graph nodes of the primal graph) from clustered segment endpoints
    first = shapely.get_coordinates(shapely.get_point(seg.geometry.values, 0))
    last = shapely.get_coordinates(shapely.get_point(seg.geometry.values, -1))
    end_labels = _cluster(np.vstack([first, last]), tol)
    seg["node_u"] = end_labels[: len(seg)]
    seg["node_v"] = end_labels[len(seg) :]
    node_deg = pd.Series(np.r_[seg["node_u"], seg["node_v"]]).value_counts()
    seg["deg_u"] = seg["node_u"].map(node_deg).astype(int)
    seg["deg_v"] = seg["node_v"].map(node_deg).astype(int)

    edges = line_graph_edges(seg)
    stats = graph_stats(seg, edges)
    stats["unnoded_crossings"] = count_unnoded_crossings(seg, tol)
    return SegmentGraph(seg, edges, stats)


def line_graph_edges(seg: pd.DataFrame) -> pd.DataFrame:
    ends = pd.DataFrame(
        {"node": np.r_[seg["node_u"], seg["node_v"]], "seg": np.r_[seg["seg_id"], seg["seg_id"]]}
    ).drop_duplicates()
    pairs = ends.merge(ends, on="node")
    pairs = pairs[pairs["seg_x"] < pairs["seg_y"]]
    return (
        pairs[["seg_x", "seg_y"]]
        .drop_duplicates()
        .rename(columns={"seg_x": "src", "seg_y": "dst"})
        .reset_index(drop=True)
    )


def graph_stats(seg: pd.DataFrame, edges: pd.DataFrame) -> dict:
    n = len(seg)
    if n == 0:
        return {"segments": 0, "edges": 0}
    m = coo_matrix((np.ones(len(edges)), (edges["src"], edges["dst"])), shape=(n, n))
    n_comp, comp = connected_components(m, directed=False)
    sizes = np.bincount(comp)
    deg = np.bincount(np.r_[edges["src"], edges["dst"]], minlength=n)
    return {
        "segments": int(n),
        "edges": len(edges),
        "total_miles": float(seg["length_ft"].sum() / 5280),
        "median_length_ft": float(seg["length_ft"].median()),
        "degree_mean": float(deg.mean()),
        "degree_quantiles": {q: float(np.quantile(deg, q)) for q in (0.0, 0.25, 0.5, 0.75, 0.95, 1.0)},
        "isolated_segments": int((deg == 0).sum()),
        "components": int(n_comp),
        "largest_component_share": float(sizes.max() / n),
    }


def count_unnoded_crossings(seg: gpd.GeoDataFrame, tol: float) -> int:
    """Segment pairs that cross geometrically but share no intersection node (likely overpasses)."""
    geoms = seg.geometry.values
    a, b = shapely.STRtree(geoms).query(geoms, predicate="crosses")
    keep = a < b
    a, b = a[keep], b[keep]
    nu, nv = seg["node_u"].to_numpy(), seg["node_v"].to_numpy()
    share = (nu[a] == nu[b]) | (nu[a] == nv[b]) | (nv[a] == nu[b]) | (nv[a] == nv[b])
    return int((~share).sum())


def subgraph_edges(edges: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    """Edges whose both ends are in the boolean mask `keep` (indexed by seg_id)."""
    m = keep[edges["src"].to_numpy()] & keep[edges["dst"].to_numpy()]
    return edges[m]


def k_hop(edges: pd.DataFrame, seeds: np.ndarray, k: int, n: int) -> np.ndarray:
    """Boolean mask of segments within k hops of any seed segment (seeds included)."""
    mask = np.zeros(n, dtype=bool)
    mask[seeds] = True
    src, dst = edges["src"].to_numpy(), edges["dst"].to_numpy()
    for _ in range(k):
        grow = mask.copy()
        grow[dst[mask[src]]] = True
        grow[src[mask[dst]]] = True
        mask = grow
    return mask
