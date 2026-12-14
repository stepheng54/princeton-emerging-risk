"""Option A: place crashes from their street text (CLAUDE.md §7.2 fallback; decisions.md 2026-11-30).

For a crash that LRS and coordinate snapping could not place, use the NJTR-1 text fields:
  location street  +  cross street  ->  the network intersection where the two meet (same municipality)
  distance + direction from the cross street  ->  walk along the location street to the segment.

Two modes:
  * "text_sri":  the crash has a route ID (SRI) that exists in the network but no usable milepost.
                 The location street is that SRI; only the cross street is matched by name.
  * "text_name": no usable SRI. Both streets are matched by name.

Street names are matched through a name index of normalized keys -> SRIs per municipality, built from
(1) the network's own route names and (2) location text of crashes already placed by LRS in the
*training window only* (so no 2016+ information enters the index). The index holds names, not counts.

Every crash this module cannot place is returned with a reason; nothing is silently dropped.
Accuracy is measured by `validate`, which re-places LRS-matched crashes from their text alone.
"""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
import shapely

# ---------------------------------------------------------------- name normalization

_SUFFIX = {
    "STREET": "ST", "STR": "ST", "ST": "ST",
    "AVENUE": "AVE", "AVE": "AVE", "AV": "AVE", "AVN": "AVE",
    "ROAD": "RD", "RD": "RD",
    "LANE": "LN", "LN": "LN",
    "DRIVE": "DR", "DR": "DR",
    "PLACE": "PL", "PL": "PL",
    "BOULEVARD": "BLVD", "BLVD": "BLVD",
    "COURT": "CT", "CT": "CT",
    "TERRACE": "TER", "TERR": "TER", "TER": "TER",
    "PARKWAY": "PKWY", "PKWY": "PKWY",
    "HIGHWAY": "HWY", "HWY": "HWY",
    "CIRCLE": "CIR", "CIR": "CIR",
    "SQUARE": "SQ", "SQ": "SQ",
    "WAY": "WAY", "PIKE": "PIKE", "TRAIL": "TRL", "TRL": "TRL",
}
_DIRS = {"NORTH": "N", "SOUTH": "S", "EAST": "E", "WEST": "W", "N": "N", "S": "S", "E": "E", "W": "W"}
_WORDS = {"MOUNT": "MT", "SAINT": "ST", "FORT": "FT", "SQUARE": "SQ", "CROSSWICKS": "CROSSWICKS"}
_ROUTE = re.compile(
    r"^(?:US|U S|NJ|N J|RT|RTE|ROUTE|STATE ROUTE|STATE HWY|STATE HIGHWAY|SH|HWY|CR|C R|CO|CO RD|COUNTY|COUNTY ROAD|COUNTY RTE|COUNTY ROUTE|MERCER COUNTY|I|INTERSTATE)\s*-?\s*(\d{1,3})[NSEW]?\b"
)
_NOISE = re.compile(r"\b(SECONDARY|NB|SB|EB|WB|NORTHBOUND|SOUTHBOUND|EASTBOUND|WESTBOUND|BUSINESS|BUS|SPUR)\b")


def normalize(text: str | None) -> str | None:
    """Canonical key for a street name. Numbered routes -> 'RTE <n>' whatever their prefix."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return None
    t = re.sub(r"[^A-Z0-9 ]", " ", str(text).upper())
    t = _NOISE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return None
    m = _ROUTE.match(t)
    if m:
        return f"RTE {int(m.group(1))}"
    toks = t.split(" ")
    if toks and toks[0] in _DIRS and len(toks) > 1:
        toks[0] = _DIRS[toks[0]]
    toks = [_WORDS.get(w, w) for w in toks]
    if len(toks) > 1 and toks[-1] in _SUFFIX:
        toks[-1] = _SUFFIX[toks[-1]]
    return " ".join(toks)


# Route numbers that also answer to another route: old I-95 through Mercer became I-295 in 2018.
ROUTE_ALIASES = {"RTE 95": ["RTE 295"]}
_SPLIT = re.compile(r"\s*(?:/|&|\+|\bAND\b|\bAT\b)\s*")


def split_names(text: str | None) -> list[str]:
    """Crash text sometimes holds two names ('N CLINTON AVE / S CLINTON AVE'); try each part."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return []
    parts = [p for p in _SPLIT.split(str(text).upper()) if p.strip()]
    return parts if parts else [str(text)]


def loose_keys(key: str | None) -> list[str]:
    """Progressively looser variants: exact, without suffix, without suffix and direction prefix."""
    if not key:
        return []
    out = [key]
    toks = key.split(" ")
    if key.startswith("RTE "):
        return out + ROUTE_ALIASES.get(key, [])
    if len(toks) > 1 and toks[-1] in _SUFFIX.values():
        toks = toks[:-1]
        out.append(" ".join(toks))
    if len(toks) > 1 and toks[0] in _DIRS.values():
        out.append(" ".join(toks[1:]))
    return out


def muni_key(name: str | None) -> str | None:
    """Crash municipality name -> segment `muni` value (Princeton Borough/Township -> PRINCETON)."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    n = re.sub(r"\s+", " ", str(name).upper()).strip()
    if n.startswith("PRINCETON"):
        return "PRINCETON"
    return n


# ---------------------------------------------------------------- name index

def build_index(segments: pd.DataFrame, located: pd.DataFrame | None = None, min_n: int = 3, min_share: float = 0.6) -> dict:
    """{(muni, loose_key): set(SRI)}.

    segments: needs sri, name, muni. located: crashes already placed by LRS (columns muni_name,
    location, sri), restricted by the caller to the training window. A learned name -> SRI pair needs
    at least `min_n` crashes and `min_share` of that name's crashes in the municipality.
    """
    idx: dict[tuple[str, str], set[str]] = defaultdict(set)
    for muni, name, sri in segments[["muni", "name", "sri"]].itertuples(index=False):
        keys = [k for part in split_names(name) for k in loose_keys(normalize(part))]
        # numbered routes: SRI 000000NN__ also answers to "RTE NN"
        m = re.match(r"^0*(\d{1,3})_", sri or "")
        if m and str(sri).startswith("0000"):
            keys.append(f"RTE {int(m.group(1))}")
        for k in keys:
            idx[(muni, k)].add(sri)
            idx[("*", k)].add(sri)
    if located is not None and len(located):
        L = located.assign(m=located["muni_name"].map(muni_key), k=located["location"].map(lambda t: normalize((split_names(t) or [None])[0]))).dropna(subset=["m", "k", "sri"])
        c = L.groupby(["m", "k", "sri"]).size().rename("n").reset_index()
        tot = c.groupby(["m", "k"])["n"].transform("sum")
        c = c[(c["n"] >= min_n) & (c["n"] / tot >= min_share)]
        for m_, k, sri in c[["m", "k", "sri"]].itertuples(index=False):
            for kk in loose_keys(k):
                idx[(m_, kk)].add(sri)
                idx[("*", kk)].add(sri)
    return dict(idx)


def lookup(idx: dict, muni: str, text: str | None) -> set[str]:
    """SRIs whose name matches `text`: in the crash's municipality first, else anywhere in the county
    (streets on a municipal boundary). The intersection test downstream still requires the meeting
    node to touch the crash's municipality, which keeps the county-wide fallback local."""
    out: set[str] = set()
    for part in split_names(text):
        for scope in (muni, "*"):
            hit = set()
            for k in loose_keys(normalize(part)):
                hit = idx.get((scope, k), set())
                if hit:
                    break
            if hit:
                out |= hit
                break
    return out


# ---------------------------------------------------------------- network topology

class Topology:
    """Per-SRI node -> incident segments, with segment end coordinates for direction / walking."""

    def __init__(self, segments: pd.DataFrame):
        g = segments.geometry.values
        self.first = shapely.get_coordinates(shapely.get_point(g, 0))
        self.last = shapely.get_coordinates(shapely.get_point(g, -1))
        self.u = segments["node_u"].to_numpy()
        self.v = segments["node_v"].to_numpy()
        self.sri = segments["sri"].to_numpy()
        self.muni = segments["muni"].to_numpy()
        self.length = segments["length_ft"].to_numpy()
        self.sri_nodes: dict[str, set[int]] = defaultdict(set)
        self.at: dict[tuple[str, int], list[int]] = defaultdict(list)  # (sri, node) -> seg ids
        self.node_munis: dict[int, set[str]] = defaultdict(set)
        self.node_xy: dict[int, np.ndarray] = {}
        for i, (s, a, b, m) in enumerate(zip(self.sri, self.u, self.v, self.muni)):
            for n, xy in ((a, self.first[i]), (b, self.last[i])):
                self.sri_nodes[s].add(n)
                self.at[(s, n)].append(i)
                self.node_munis[n].add(m)
                self.node_xy.setdefault(n, xy)

    def other_end(self, seg: int, node: int) -> tuple[int, np.ndarray]:
        return (self.v[seg], self.last[seg]) if self.u[seg] == node else (self.u[seg], self.first[seg])


_COMPASS = {"N": np.array([0.0, 1.0]), "S": np.array([0.0, -1.0]), "E": np.array([1.0, 0.0]), "W": np.array([-1.0, 0.0])}


def _unit(v):
    n = np.hypot(*v)
    return v / n if n > 0 else v


def _pick_by_hash(crash_id: str, options: list[int]) -> int:
    return sorted(options)[int(str(crash_id)[:8], 16) % len(options)]


def _walk(top: Topology, sri: str, node: int, first_seg: int, dist: float) -> int:
    """Follow route `sri` from `node` through `first_seg`, continuing straight, for `dist` feet."""
    seg, here = first_seg, node
    remaining = dist
    for _ in range(50):
        if remaining <= top.length[seg]:
            return seg
        remaining -= top.length[seg]
        nxt, nxt_xy = top.other_end(seg, here)
        heading = _unit(nxt_xy - top.node_xy[here])
        cands = [s for s in top.at[(sri, nxt)] if s != seg]
        if not cands:
            return seg  # route ends: keep the last segment
        best = max(cands, key=lambda s: float(_unit(top.other_end(s, nxt)[1] - top.node_xy[nxt]) @ heading))
        seg, here = best, nxt
    return seg


def place_one(top: Topology, crash_id, muni: str, primary: set[str], cross: set[str], dist: float | None, direction: str | None,
              max_dist_ft: float, cluster_ft: float) -> tuple[int | None, str]:
    """Return (seg_id or None, reason/quality)."""
    primary = {p for p in primary if p in top.sri_nodes}
    cross = {c for c in cross if c in top.sri_nodes} - primary
    if not primary:
        return None, "location_street_not_found"
    if not cross:
        return None, "cross_street_not_found"
    cands = []
    for p in primary:
        pn = top.sri_nodes[p]
        for c in cross:
            for n in pn & top.sri_nodes[c]:
                if muni in top.node_munis[n]:
                    cands.append((p, n))
    if not cands:
        return None, "no_intersection_found"
    xy = np.array([top.node_xy[n] for _, n in cands])
    if np.max(np.hypot(*(xy - xy[0]).T)) > cluster_ft:
        return None, "ambiguous_intersection"
    p, node = sorted(cands)[0]
    if dist is not None and not np.isnan(dist) and dist > max_dist_ft:
        return None, "too_far_from_cross_street"
    incident = top.at[(p, node)]
    at_intersection = dist is None or np.isnan(dist) or dist <= 0
    if at_intersection:
        return _pick_by_hash(crash_id, incident), "at_intersection"
    if direction in _COMPASS:
        d = _COMPASS[direction]
        scored = [(float(_unit(top.other_end(s, node)[1] - top.node_xy[node]) @ d), s) for s in incident]
        score, first = max(scored)
        if score > 0:
            return _walk(top, p, node, first, dist), "offset_with_direction"
    first = incident[0] if len(incident) == 1 else _pick_by_hash(crash_id, incident)
    return _walk(top, p, node, first, dist), "offset_side_unknown"


def geocode(crashes: pd.DataFrame, segments: pd.DataFrame, idx: dict, max_dist_ft: float = 2640.0, cluster_ft: float = 300.0,
            use_sri: bool = True, top: Topology | None = None) -> pd.DataFrame:
    """Place each crash; returns crash_id, seg_id (nullable), method, quality (reason when unplaced)."""
    top = top or Topology(segments)
    known_sri = set(top.sri_nodes)
    rows = []
    for r in crashes[["crash_id", "muni_name", "location", "cross_street", "sri", "dist_cross_ft", "dir_cross"]].itertuples(index=False):
        muni = muni_key(r.muni_name)
        if not r.cross_street or (isinstance(r.cross_street, float)):
            rows.append((r.crash_id, None, None, "no_cross_street"))
            continue
        if use_sri and isinstance(r.sri, str) and r.sri in known_sri:
            method, primary = "text_sri", {r.sri}
        else:
            method, primary = "text_name", lookup(idx, muni, r.location)
        seg, q = place_one(top, r.crash_id, muni, primary, lookup(idx, muni, r.cross_street), r.dist_cross_ft,
                           r.dir_cross if isinstance(r.dir_cross, str) else None, max_dist_ft, cluster_ft)
        rows.append((r.crash_id, seg, method if seg is not None else None, q))
    out = pd.DataFrame(rows, columns=["crash_id", "seg_id", "method", "quality"])
    out["seg_id"] = out["seg_id"].astype("Int64")
    return out


def validate(crashes: pd.DataFrame, matches: pd.DataFrame, segments: pd.DataFrame, idx: dict, edges: pd.DataFrame, **kw) -> pd.DataFrame:
    """Re-place LRS-matched crashes from their text alone (milepost hidden) and compare to the LRS
    segment. Returns one row per test crash: placed?, exact segment?, within one hop?"""
    truth = matches.loc[matches["method"] == "lrs", ["crash_id", "seg_id"]].rename(columns={"seg_id": "true_seg"})
    test = crashes.merge(truth, on="crash_id")
    test = test[test["cross_street"].fillna("").str.len() > 0]
    top = Topology(segments)
    out = []
    for use_sri, label in ((True, "text_sri"), (False, "text_name")):
        g = geocode(test, segments, idx, use_sri=use_sri, top=top, **kw)
        g = g.merge(test[["crash_id", "true_seg", "year", "road_system"]], on="crash_id")
        g["mode"] = label
        out.append(g)
    v = pd.concat(out, ignore_index=True)
    nb = defaultdict(set)
    for s, d in edges[["src", "dst"]].itertuples(index=False):
        nb[s].add(d)
        nb[d].add(s)
    v["placed"] = v["seg_id"].notna().to_numpy(bool)
    v["exact"] = v["placed"] & (v["seg_id"].fillna(-1).to_numpy() == v["true_seg"].to_numpy())
    hop = np.array([bool(p) and int(s) in nb[t] for p, s, t in zip(v["placed"], v["seg_id"].fillna(-1), v["true_seg"])], bool)
    v["within_1hop"] = v["exact"].to_numpy() | hop
    return v
