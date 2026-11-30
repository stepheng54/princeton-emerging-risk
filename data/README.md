# data/

| Folder | Contents | In git? |
|---|---|---|
| `raw/` | Downloaded source files, untouched (NJDOT crashes, roadway network, boundaries) | **No** |
| `interim/` | Cleaned / clipped / reprojected layers, matched crashes | No |
| `processed/` | Model-ready graphs, feature matrices, cached tensors | No |

Every raw file gets a provenance entry (URL, access date, vintage, SHA-256) in [`docs/data-notes.md`](../docs/data-notes.md).
Raw crash records and any person-level fields are never committed.
