"""Write a styled QGIS project (.qgs) beside the screening GeoPackages, with relative paths.

Two layers: the screening tiers (on) and the descriptive local-street layer (off). Plain XML, so no
QGIS install is needed to build it.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from emerging_risk.viz.descriptive import CLASSES
from emerging_risk.viz.export import tier_qml

LOCAL_STYLE = {"0": ("217,217,217,255", "0.2"), "1": ("158,202,225,255", "0.5"), "2-3": ("66,146,198,255", "0.8"), "4+": ("8,48,107,255", "1.2")}


def _srs(parent: ET.Element, tag: str, authid: str) -> None:
    srs = ET.SubElement(ET.SubElement(parent, tag), "spatialrefsys")
    ET.SubElement(srs, "srid").text = authid.split(":")[1]
    ET.SubElement(srs, "authid").text = authid


def _local_renderer() -> ET.Element:
    r = ET.Element("renderer-v2", type="categorizedSymbol", attr="count_class", enableorderby="0", forceraster="0", symbollevels="0")
    cats, syms = ET.SubElement(r, "categories"), ET.SubElement(r, "symbols")
    for i, (_, _, label) in enumerate(CLASSES):
        color, width = LOCAL_STYLE[label]
        ET.SubElement(cats, "category", render="true", symbol=str(i), value=label, label=f"{label} recorded crashes")
        sym = ET.SubElement(syms, "symbol", type="line", name=str(i), alpha="1", clip_to_extent="1", force_rhr="0")
        opts = ET.SubElement(ET.SubElement(sym, "layer", {"class": "SimpleLine", "enabled": "1", "locked": "0", "pass": "0"}), "Option", type="Map")
        for k, v in (("line_color", color), ("line_width", width), ("line_width_unit", "MM")):
            ET.SubElement(opts, "Option", name=k, type="QString", value=v)
    return r


def write(folder: Path, bounds, authid: str, caveat: str) -> Path:
    """folder must hold princeton_screening.gpkg and princeton_local_streets_recorded.gpkg."""
    tiers = ET.fromstring(tier_qml().split("\n")[-1].split("'SYSTEM'>")[-1]).find("renderer-v2")
    layers = [
        ("screening", "Screening tiers (not a forecast)", "princeton_screening.gpkg", "princeton_screening", tiers, True),
        ("local_streets", "Local streets: recorded crashes, descriptive only", "princeton_local_streets_recorded.gpkg",
         "local_streets_recorded", _local_renderer(), False),
    ]
    root = ET.Element("qgis", version="3.34.0", projectname="Princeton screening map")
    ET.SubElement(root, "title").text = "Princeton screening map"
    _srs(root, "projectCrs", authid)
    tree, proj, order = ET.SubElement(root, "layer-tree-group"), ET.Element("projectlayers"), ET.Element("layerorder")
    for lid, title, file, table, renderer, on in layers:
        if not (folder / file).exists():
            raise FileNotFoundError(folder / file)
        src = f"./{file}|layername={table}"
        ET.SubElement(tree, "layer-tree-layer", id=lid, name=title, checked="Qt::Checked" if on else "Qt::Unchecked",
                      expanded="1", providerKey="ogr", source=src)
        ml = ET.SubElement(proj, "maplayer", type="vector", geometry="Line", wkbType="LineString")
        for k, v in (("id", lid), ("datasource", src), ("layername", title), ("abstract", caveat)):
            ET.SubElement(ml, k).text = v
        _srs(ml, "srs", authid)
        ET.SubElement(ml, "provider", encoding="UTF-8").text = "ogr"
        ml.append(renderer)
        ET.SubElement(order, "layer", id=lid)
    canvas = ET.SubElement(root, "mapcanvas", name="theMapCanvas")
    ET.SubElement(canvas, "units").text = "US survey feet"
    ext = ET.SubElement(canvas, "extent")
    for k, v in zip(("xmin", "ymin", "xmax", "ymax"), bounds):
        ET.SubElement(ext, k).text = f"{v:.3f}"
    _srs(canvas, "destinationsrs", authid)
    root.extend([proj, order])
    out = folder / "princeton_screening.qgs"
    body = ET.tostring(root, encoding="unicode")
    out.write_text(f"<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>\n{body}\n", encoding="utf-8")
    return out
