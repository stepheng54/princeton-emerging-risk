# princeton-emerging-risk

A graph neural network that screens Princeton streets for emerging crash risk, trained on Mercer County crash data (excluding Princeton) and validated with a temporal backtest.

**A screening aid, not a forecast.** Outputs identify segments with *elevated structural risk*: segments that share characteristics with locations that later saw elevated crashes. They do not say a street "is dangerous." Every ranked output carries its uncertainty.

CEE 420 Urban AI, Princeton, Fall 2026.

## Approach in brief

- **Graph:** NJDOT roadway segments as nodes; edges between segments that share an intersection.
- **Train:** Mercer County minus Princeton (and a one-hop buffer ring), crashes 2001–2015.
- **Test:** Princeton (never seen in training), and a temporal backtest against 2016–2023 crashes.
- **Models:** inductive GraphSAGE with a zero-inflated count head; LightGBM and naive baselines on identical features and splits.
- **Output:** three-tier Princeton map (confirmed / emerging / low) with confidence bands, as a GeoPackage + QGIS project.

## Repository layout

```
├── configs/               # YAML configs (seeds, year windows, CRS, model hyperparameters)
├── data/                  # contents gitignored; see data/README.md
│   ├── raw/               #   untouched downloads
│   ├── interim/           #   cleaned / clipped / matched
│   └── processed/         #   model-ready graphs and tensors
├── docs/
│   ├── data-notes.md      # provenance + results of every [VERIFY] check
│   ├── decisions.md       # open/settled design decisions
│   └── ai-log.md          # what the AI produced vs. what I verified
├── notebooks/             # exploration only
├── outputs/               # maps, figures, tables, QGIS project, model checkpoints
├── scripts/               # one command per pipeline stage (01 … 08)
├── src/emerging_risk/
│   ├── data/              # acquisition, provenance, boundaries, roads, crashes, crash→segment matching
│   ├── graph/             # segment graph construction, PyG conversion
│   ├── features/          # structural features, network features, preprocessing
│   ├── splits/            # spatial split, temporal windows, labels  (leakage-critical)
│   ├── models/            # naive, LightGBM, GraphSAGE, count heads, training loop
│   ├── eval/              # metrics, bootstrap CIs, backtest, paired comparison
│   └── viz/               # risk tiers, static maps, GeoPackage/QGIS export
└── tests/                 # leakage, matcher, and privacy tests
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. CPU only; PyTorch installs from the CPU wheel index.

```bash
uv sync
uv run pytest
```

## Pipeline

Each stage is idempotent and caches its output.

| Stage | Command | Produces |
|---|---|---|
| 1 | `uv run python scripts/01_acquire_data.py` | `data/raw/`, provenance in `docs/data-notes.md` |
| 2 | `uv run python scripts/02_build_graph.py` | segment graph + graph stats |
| 3 | `uv run python scripts/03_match_crashes.py` | crash→segment matches, match-rate report, QA sample |
| 4 | `uv run python scripts/04_build_features.py` | features, labels, splits |
| 5 | `uv run python scripts/05_train_baselines.py` | naive + LightGBM baselines |
| 6 | `uv run python scripts/06_train_gnn.py` | GraphSAGE model |
| 7 | `uv run python scripts/07_backtest.py` | backtest + graph-vs-baseline tables with CIs |
| 8 | `uv run python scripts/08_make_maps.py` | Princeton three-tier map, GeoPackage, QGIS project |

## Data and privacy

Public data only: NJDOT crash records and the NJDOT Roadway Network, plus public boundary layers. Raw crash records are never committed, and person-level fields (driver, occupant, vehicle identifiers) are never loaded. Sources and terms are logged in [`docs/data-notes.md`](docs/data-notes.md).

## Limitations

Princeton's crash counts are too sparse for per-segment statistical claims. The road network is a recent snapshot applied to 2001–2023 crashes. Structural similarity is not causation. See the write-up for the full honest-limits statement.
