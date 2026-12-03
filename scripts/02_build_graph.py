"""Stage 2: split routes into segments, build the line graph, assign municipality and region.

Writes data/interim/segments.gpkg, data/interim/adjacency.parquet, outputs/tables/graph_stats.json.
Usage: uv run python scripts/02_build_graph.py [--force]
"""

import numpy as np

from emerging_risk import paths
from emerging_risk.data import boundaries, roads
from emerging_risk.graph import build
from emerging_risk.graph.build import graph_stats, subgraph_edges
from emerging_risk.pipeline import args_and_config, require, write_json
from emerging_risk.splits import spatial


def main() -> None:
    a, cfg = args_and_config(__doc__)
    require(paths.RAW_ROADS, paths.RAW_BOUNDARIES)
    if paths.SEGMENTS.exists() and not a.force:
        print("segments exist; use --force to rebuild")
        return
    g = cfg["graph"]
    routes = roads.load_routes(cfg)
    sg = build.build(routes, g["node_tolerance_ft"], g["min_segment_ft"], g["max_segment_ft"])
    seg, edges = sg.segments, sg.edges

    seg["muni"] = spatial.assign_municipality(seg, boundaries.municipalities(cfg)).to_numpy()
    seg["region"] = spatial.assign_region(seg["muni"], edges, cfg["region"]["test_municipality"], cfg["region"]["buffer_hops"]).to_numpy()

    stats = {"all": sg.stats, "routes": len(routes), "segments_by_region": seg["region"].value_counts().to_dict()}
    for region in ("train", "test"):
        keep = (seg["region"] == region).to_numpy()
        stats[region] = graph_stats(seg[keep].reset_index(drop=True).assign(seg_id=np.arange(keep.sum())),
                                    _relabel(subgraph_edges(edges, keep), keep))
    stats["segments_by_muni"] = seg["muni"].value_counts().to_dict()

    seg.drop(columns=["route_ix"]).to_file(paths.SEGMENTS, driver="GPKG")
    edges.to_parquet(paths.ADJACENCY, index=False)
    write_json(stats, paths.SHARED_TABLES / "graph_stats.json")
    print(f"segments={len(seg)} edges={len(edges)} by region={stats['segments_by_region']}")
    print(f"train graph: {stats['train']['segments']} segments, test graph: {stats['test']['segments']} segments")
    print(f"unnoded crossings (likely grade separations): {sg.stats['unnoded_crossings']}")


def _relabel(edges, keep):
    new = np.cumsum(keep) - 1
    return edges.assign(src=new[edges["src"]], dst=new[edges["dst"]])


if __name__ == "__main__":
    main()
