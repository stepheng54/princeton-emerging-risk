"""GeoPackage export with an embedded default QGIS style (CLAUDE.md §9.1).

The tier layer is written to outputs/qgis/princeton_screening.gpkg. Its categorized style is stored
in the GeoPackage `layer_styles` table (the mechanism QGIS itself uses), so dragging the file into
QGIS opens it already styled. The same style is also written as a sidecar .qml for manual loading.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

COLORS = {"not_rated": "224,224,224,255", "low": "189,189,189,255", "confirmed": "215,48,31,255", "emerging": "253,141,60,255"}
WIDTHS = {"not_rated": "0.2", "low": "0.3", "confirmed": "1.1", "emerging": "1.1"}
LABELS = {
    "not_rated": "Not rated (local street, ramp, or short segment)",
    "low": "Low (not flagged)",
    "confirmed": "Confirmed: elevated structural risk + crash history",
    "emerging": "Emerging: elevated structural risk, little history (verify in field)",
}


def tier_qml() -> str:
    cats, syms = [], []
    for i, tier in enumerate(("not_rated", "low", "confirmed", "emerging")):
        cats.append(f'<category render="true" symbol="{i}" value="{tier}" label="{LABELS[tier]}"/>')
        syms.append(
            f'<symbol type="line" name="{i}" alpha="1" clip_to_extent="1" force_rhr="0">'
            '<layer class="SimpleLine" enabled="1" locked="0" pass="0"><Option type="Map">'
            f'<Option name="line_color" type="QString" value="{COLORS[tier]}"/>'
            f'<Option name="line_width" type="QString" value="{WIDTHS[tier]}"/>'
            '<Option name="line_width_unit" type="QString" value="MM"/>'
            '<Option name="capstyle" type="QString" value="round"/>'
            "</Option></layer></symbol>"
        )
    return (
        "<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>"
        '<qgis version="3.34" styleCategories="Symbology">'
        '<renderer-v2 type="categorizedSymbol" attr="tier" enableorderby="0" forceraster="0" symbollevels="0">'
        f"<categories>{''.join(cats)}</categories><symbols>{''.join(syms)}</symbols>"
        "</renderer-v2></qgis>"
    )


def embed_style(gpkg: Path, layer: str, qml: str, geom_col: str = "geom") -> None:
    con = sqlite3.connect(gpkg)
    try:
        con.execute(
            """CREATE TABLE IF NOT EXISTS layer_styles (
                id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT, f_table_schema TEXT,
                f_table_name TEXT, f_geometry_column TEXT, styleName TEXT, styleQML TEXT, styleSLD TEXT,
                useAsDefault BOOLEAN, description TEXT, owner TEXT, ui TEXT, update_time DATETIME)"""
        )
        con.execute(
            "INSERT OR IGNORE INTO gpkg_contents (table_name, data_type, identifier, last_change) VALUES (?,?,?,?)",
            ("layer_styles", "attributes", "layer_styles", datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")),
        )
        con.execute("DELETE FROM layer_styles WHERE f_table_name = ?", (layer,))
        con.execute(
            "INSERT INTO layer_styles (f_table_catalog, f_table_schema, f_table_name, f_geometry_column, styleName, "
            "styleQML, styleSLD, useAsDefault, description, owner, ui, update_time) VALUES ('', '', ?, ?, ?, ?, '', 1, ?, '', '', ?)",
            (layer, geom_col, f"{layer}_tiers", qml, "Screening tiers", datetime.now(UTC).isoformat()),
        )
        con.commit()
    finally:
        con.close()


def write_gpkg(gdf, path: Path, layer: str = "princeton_screening") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    gdf.to_file(path, layer=layer, driver="GPKG")
    qml = tier_qml()
    embed_style(path, layer, qml, geom_col=gdf.geometry.name if gdf.geometry.name != "geometry" else "geom")
    path.with_suffix(".qml").write_text(qml, encoding="utf-8")
    return path
