"""Mercer County and municipal boundary polygons (NJOGIS), in EPSG:3424.

Princeton is defined by the current municipal polygon (MUN='PRINCETON', MUN_CODE 1114) for all
years. Municipality codes in crash records are never used to include or exclude Princeton: the
2013 Borough/Township consolidation changed the codes (CLAUDE.md §5.1, §6).
"""

from __future__ import annotations

import geopandas as gpd

from emerging_risk import paths
from emerging_risk.data import arcgis, provenance

NJOGIS_TERMS = (
    "NJOGIS custom terms: not survey data, polygons are not legal boundaries; acknowledge NJOGIS; "
    "NJ Conditions of Use (nj.gov/nj/legal.html)"
)


def fetch(cfg: dict) -> None:
    """Download Mercer County + its municipalities into data/raw/boundaries.gpkg."""
    src = cfg["sources"]["arcgis"]
    county = cfg["region"]["county"]
    crs = cfg["crs"]

    counties = arcgis.query(src["counties"], where=f"COUNTY='{county}'").to_crs(crs)
    munis = arcgis.query(src["municipalities"], where=f"COUNTY='{county}'").to_crs(crs)
    if len(counties) != 1:
        raise RuntimeError(f"expected 1 county polygon for {county}, got {len(counties)}")
    if (munis["MUN"] == cfg["region"]["test_municipality"]).sum() != 1:
        raise RuntimeError("test municipality not found exactly once")

    out = paths.RAW_BOUNDARIES
    out.parent.mkdir(parents=True, exist_ok=True)
    counties.to_file(out, layer="county", driver="GPKG")
    munis.to_file(out, layer="municipalities", driver="GPKG", mode="a")
    provenance.record(
        "boundaries",
        out,
        source=f"{src['counties']} ; {src['municipalities']}",
        vintage="NJOGIS hosted layers (2020 census-era attributes)",
        terms=NJOGIS_TERMS,
        n_municipalities=len(munis),
    )


def county(cfg: dict) -> gpd.GeoDataFrame:
    return gpd.read_file(paths.RAW_BOUNDARIES, layer="county").to_crs(cfg["crs"])


def municipalities(cfg: dict) -> gpd.GeoDataFrame:
    g = gpd.read_file(paths.RAW_BOUNDARIES, layer="municipalities").to_crs(cfg["crs"])
    return g[["MUN", "MUN_CODE", "geometry"]].rename(columns={"MUN": "muni", "MUN_CODE": "muni_code"})


def test_polygon(cfg: dict):
    m = municipalities(cfg)
    return m.loc[m["muni"] == cfg["region"]["test_municipality"], "geometry"].union_all()
