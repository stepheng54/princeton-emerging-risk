"""The generated QGIS project is valid XML and points at layers that exist, by relative path."""

import xml.etree.ElementTree as ET

import geopandas as gpd
from shapely.geometry import LineString

from emerging_risk.viz import qgis_project
from tests.conftest import CRS


def test_project_layers_resolve(tmp_path):
    g = gpd.GeoDataFrame({"tier": ["low"], "count_class": ["1"]}, geometry=[LineString([(0, 0), (1, 1)])], crs=CRS)
    g.to_file(tmp_path / "princeton_screening.gpkg", layer="princeton_screening", driver="GPKG")
    g.to_file(tmp_path / "princeton_local_streets_recorded.gpkg", layer="local_streets_recorded", driver="GPKG")
    p = qgis_project.write(tmp_path, g.total_bounds, CRS, "caveat")
    root = ET.fromstring(p.read_text(encoding="utf-8"))
    layers = list(root.iter("maplayer"))
    assert len(layers) == 2
    for m in layers:
        file, layer = m.find("datasource").text.split("|layername=")
        assert file.startswith("./")
        assert m.find("renderer-v2").get("attr") in gpd.read_file(tmp_path / file, layer=layer).columns
    assert [x.get("checked") for x in root.iter("layer-tree-layer")] == ["Qt::Checked", "Qt::Unchecked"]
