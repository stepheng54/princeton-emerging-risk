"""Minimal paginated client for public ArcGIS FeatureServer layers (no API key, no cost).

Queries return GeoJSON in WGS84 (the only CRS GeoJSON allows); callers reproject to EPSG:3424.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any

import geopandas as gpd
import pandas as pd

USER_AGENT = "emerging-risk-research/0.1 (python urllib)"


def _get(url: str, params: dict[str, Any], retries: int = 4) -> dict[str, Any]:
    full = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if "error" in payload:
                raise RuntimeError(f"ArcGIS error from {url}: {payload['error']}")
            return payload
        except (OSError, RuntimeError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def layer_info(url: str) -> dict[str, Any]:
    return _get(url, {"f": "json"})


def query(
    url: str,
    where: str = "1=1",
    envelope: tuple[float, float, float, float] | None = None,
    envelope_wkid: int = 3424,
    out_fields: str = "*",
    page_size: int | None = None,
) -> gpd.GeoDataFrame:
    """Fetch every feature matching `where` (and optional envelope), paging through results."""
    info = layer_info(url)
    page = page_size or int(info.get("maxRecordCount") or 1000)
    base: dict[str, Any] = {
        "where": where,
        "outFields": out_fields,
        "returnGeometry": "true",
        "outSR": 4326,
        "f": "geojson",
        "orderByFields": info.get("objectIdField") or "OBJECTID",
    }
    if envelope:
        base.update(
            geometry=",".join(str(v) for v in envelope),
            geometryType="esriGeometryEnvelope",
            inSR=envelope_wkid,
            spatialRel="esriSpatialRelIntersects",
        )
    count_params = {k: v for k, v in base.items() if k not in ("orderByFields", "outSR", "outFields")}
    resp = _get(f"{url}/query", {**count_params, "returnCountOnly": "true", "f": "json"})
    if "count" not in resp:
        raise RuntimeError(f"{url}: unexpected count response {str(resp)[:300]}")
    expected = resp["count"]

    frames: list[gpd.GeoDataFrame] = []
    offset = 0
    while offset < expected:
        data = _get(f"{url}/query", {**base, "resultOffset": offset, "resultRecordCount": page})
        feats = data.get("features", [])
        if not feats:
            break
        frames.append(gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326"))
        offset += len(feats)
    gdf = pd.concat(frames, ignore_index=True) if frames else gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4326")
    if len(gdf) != expected:
        raise RuntimeError(f"{url}: expected {expected} features, got {len(gdf)}")
    return gdf
