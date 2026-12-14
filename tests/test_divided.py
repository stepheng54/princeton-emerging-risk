"""Divided-road label repair: extra lines lose labels, their crashes move to the parent route."""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString

from emerging_risk.splits import divided
from tests.conftest import CRS


def _roads():
    rows = [
        ("R__", "R__", "I-1", 0, 0),
        ("R__", "R__", "I-1", 1000, 0),
        ("R_S", "R__", "I-1 SECONDARY", 1000, 60),
        ("RE_", "R__", "I-1 EXPRESS", 0, 90),
        ("Q_S", "Q__", "Q SECONDARY", 0, 9000),
        ("E__", "E__", "EXPRESSWAY DR", 0, 500),
    ]
    geom = [LineString([(x, y), (x + 1000, y)]) for *_, x, y in rows]
    df = pd.DataFrame([r[:3] for r in rows], columns=["sri", "parent_sri", "name"])
    return gpd.GeoDataFrame(df.assign(seg_id=np.arange(len(df))), geometry=geom, crs=CRS)


def test_extra_lines_and_reassignment():
    seg = _roads()
    extra = divided.is_extra_line(seg)
    assert extra.tolist() == [False, False, True, True, True, False]
    pm = divided.parent_map(seg, extra, 1500)
    assert pm.to_dict() == {2: 1, 3: 0}  # Q has no primary in the network
    m = pd.DataFrame({"crash_id": list("abcd"), "seg_id": [0, 2, 3, 4]})
    out, rep = divided.reassign(m, seg.loc[extra, "seg_id"].to_numpy(), pm)
    assert dict(zip(out["crash_id"], out["seg_id"])) == {"a": 0, "b": 1, "c": 0}
    assert rep == {"on_extra_lines": 3, "moved_to_parent": 2, "no_parent_dropped": 1}
