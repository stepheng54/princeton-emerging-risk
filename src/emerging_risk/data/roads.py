"""NJDOT road layers for Mercer County, in EPSG:3424.

Three NJDOT ArcGIS layers, all keyed by SRI (Standard Route Identifier) + milepost range:
  * roads            - NJ Roadway Network (official LRS). One feature per route, MP_START..MP_END.
  * functional_class - f_system_code 1-7 (FHWA), post-2020-census update.
  * aadt             - AADT by station segment, yearly columns AADT_2009..AADT_2024.
                       Covers state/county/federal-aid routes; mostly missing on local streets.

Known limitation (CLAUDE.md §5.2): the network and functional class are current snapshots, used
for 2001-2023 crashes. AADT is the only attribute with year-specific values.
"""

from __future__ import annotations

import geopandas as gpd

from emerging_risk import paths
from emerging_risk.data import arcgis, boundaries, provenance

NJDOT_TERMS = "NJDOT public GIS data; NJ Conditions of Use (nj.gov/nj/legal.html)"

ROAD_FIELDS = "SRI,MP_START,MP_END,SLD_NAME,ROUTE_SUBTYPE,ACTIVE,PARENT_SRI,DIRECTION"


def fetch(cfg: dict) -> None:
    """Download the three road layers intersecting Mercer's bounding box into data/raw/roads.gpkg."""
    src = cfg["sources"]["arcgis"]
    env = tuple(boundaries.county(cfg).total_bounds)
    out = paths.RAW_ROADS
    layers = {
        "roads": arcgis.query(src["roads"], envelope=env, out_fields=ROAD_FIELDS),
        "functional_class": arcgis.query(src["functional_class"], envelope=env),
        "aadt": arcgis.query(src["aadt"], envelope=env),
    }
    for i, (name, gdf) in enumerate(layers.items()):
        gdf.to_crs(cfg["crs"]).to_file(out, layer=name, driver="GPKG", mode="w" if i == 0 else "a")
    provenance.record(
        "roads",
        out,
        source=" ; ".join(src[k] for k in layers),
        vintage="NJDOT hosted layers as served on access date (network is a current snapshot)",
        terms=NJDOT_TERMS,
        counts={k: len(v) for k, v in layers.items()},
    )


def _norm_sri(s):
    return s.astype("string").str.strip().str.upper()


def load_routes(cfg: dict) -> gpd.GeoDataFrame:
    """Active routes intersecting Mercer County, one row per SRI, single-part where possible."""
    g = gpd.read_file(paths.RAW_ROADS, layer="roads").to_crs(cfg["crs"])
    g = g[g["ACTIVE"].astype("string").str.upper().eq("Y")].copy()
    g["sri"] = _norm_sri(g["SRI"])
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    county = boundaries.county(cfg).geometry.union_all()
    g = g[g.intersects(county)]
    g = g.rename(
        columns={
            "MP_START": "mp_start",
            "MP_END": "mp_end",
            "SLD_NAME": "name",
            "ROUTE_SUBTYPE": "route_subtype",
            "PARENT_SRI": "parent_sri",
        }
    )
    g["mp_start"] = g["mp_start"].astype(float)
    g["mp_end"] = g["mp_end"].astype(float)
    # The same SRI can appear in several features (e.g. split by edits): keep them all; each is
    # split into segments independently and keeps its own milepost range.
    return g[["sri", "parent_sri", "name", "route_subtype", "mp_start", "mp_end", "geometry"]].reset_index(drop=True)


def load_events(cfg: dict, layer: str) -> gpd.GeoDataFrame:
    """Linear event table (functional_class or aadt) with normalized sri/mp_start/mp_end columns."""
    g = gpd.read_file(paths.RAW_ROADS, layer=layer)
    g.columns = [c if c == "geometry" else c.lower() for c in g.columns]
    g["sri"] = _norm_sri(g["sri"])
    g["mp_start"] = g["mp_start"].astype(float)
    g["mp_end"] = g["mp_end"].astype(float)
    return g
