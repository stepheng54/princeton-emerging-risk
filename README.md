# princeton-emerging-risk

A graph neural network that screens Princeton streets for emerging crash risk, trained on Mercer County crash data (excluding Princeton) and validated with a temporal backtest.

**A screening aid, not a forecast.** Outputs identify segments with *elevated structural risk*: segments that share characteristics with locations that later saw elevated crashes. They do not say a street "is dangerous." Every ranked output carries its uncertainty.

For CEE 420 Urban AI, Princeton, Fall 2026.

**NOTE:** All of the code in this repository was generated using Claude Code, specifically Opus 5.5. One of the goals of CEE 420 was to become more proficient with agentic coding tools, and as such we were allowed to use them to whatever extent we felt necessary. I wanted to fully explore the idea of emerging risk in Princeton, so I decided to let Claude handle the technical work while I guided the direction every step of the way. I learned quite a lot about using agentic tools throughout the building process, but I've also taken a few lessons just from looking back on everything and reflecting on some of the choices I made along the way. I won't go into them as much here, but when I write up my final report I'll be sure to go in depth and link the paper here.

**ALSO:** The commit history does not reflect the actual date/time I finished each feature. This was not intentional - I got too caught up in building that I skipped out on version control. Now that I have finished building, I am working to separate everything into isolated and easily digestible commits to at least provide a broad overview of my process, step-by-step. This is not a common occurrence for me, the other projects on my profile have proper version control. The ai-log.md file provides semi-accurate dates for each milestone. 

## Approach in brief

- **Graph:** NJDOT roadway segments as nodes; edges between segments that share an intersection.
- **Train:** Mercer County minus Princeton (and a one-hop buffer ring), crashes 2001–2015.
- **Test:** Princeton (never seen in training), and a temporal backtest against 2016–2023 crashes.
- **Models:** inductive GraphSAGE with a zero-inflated count head; LightGBM and naive baselines on identical features and splits.
- **Output:** three-tier Princeton map (confirmed / emerging / low) with confidence bands, as a GeoPackage + QGIS project.

## Results

- **The emerging-risk claim could not be tested with public data.** Before 2020, only 23–38% of local-street crashes have a usable location (94% from 2020 on), so local streets would show a false "few crashes, then many" pattern. Labels were limited to state, county and interstate roads; after repairs, only 58 Mercer segments on those roads had no crash history, too few for a test.
- **Overall ranking (1,649 Mercer segments, 165 with elevated 2016–2023 crashes; PR-AUC, random = 0.10):** own crash history 0.80, GraphSAGE 0.26 [0.20, 0.35], LightGBM 0.23, same network without the graph 0.22, traffic volume only 0.16. The graph adds +0.05 [0.01, 0.09] over the no-graph network; the gain over LightGBM is borderline. These comparisons are post hoc (run after the label repairs).
- **Princeton:** 19 segments in the confirmed tier (elevated structural risk and crash history), 74 low, **0 emerging**, 896 local streets and ramps not rated. Only 10 Princeton segments saw elevated crashes in 2016–2023, so Princeton results carry wide uncertainty.
- **Hand check:** 78 of 84 sampled crash placements correct (93%, 95% CI 85–97%); the check found two matching bugs, both fixed.

Poster: [`outputs/poster/poster_final.pdf`](outputs/poster/poster_final.pdf). Full numbers and caveats: [`docs/data-notes.md`](docs/data-notes.md).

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
├── outputs/               # maps, figures, tables, QGIS project, poster
├── scripts/               # one command per pipeline stage (01 … 08), plus 09 (hand-check QA sample)
├── src/emerging_risk/
│   ├── data/              # acquisition, provenance, boundaries, roads, crashes, crash→segment matching
│   ├── graph/             # segment graph construction, PyG conversion
│   ├── features/          # structural features, network features, preprocessing
│   ├── splits/            # spatial split, temporal windows, labels  (leakage-critical)
│   ├── models/            # naive, LightGBM, GraphSAGE, count heads, training loop
│   ├── eval/              # metrics, bootstrap CIs, backtest, paired comparison
│   └── viz/               # risk tiers, static maps, GeoPackage/QGIS export
└── tests/                 # leakage, privacy, matcher, geocoder, divided-road, graph, model, metrics, QGIS tests
```

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. CPU only; PyTorch installs from the CPU wheel index.
If `uv` is not on your PATH, `pip install uv` and use `python -m uv` in place of `uv`.

```bash
uv sync
uv run pytest
```

### Crash data (manual download)

dot.nj.gov blocks scripted downloads, so the NJDOT crash tables are fetched by hand. Save each file
below into `data/raw/crashes/` without renaming it (22 files, about 0.5 MB each). Running
`uv run python scripts/01_acquire_data.py` prints any that are still missing.

`https://dot.nj.gov/transportation/refdata/accident/{YEAR}/Mercer{YEAR}Accidents.zip` for YEAR = 2001–2018 and 2020–2023.
2019 is not published as a raw file (NJDOT moved 2019+ to its Crash Data Portal) and is excluded.

Boundaries, the road network, functional class, and AADT are fetched automatically from public ArcGIS services.

## Pipeline

Each stage is idempotent and caches its output.

| Stage | Command | Produces |
|---|---|---|
| 1 | `uv run python scripts/01_acquire_data.py` | `data/raw/`, provenance in `docs/data-notes.md` |
| 2 | `uv run python scripts/02_build_graph.py` | segment graph + graph stats |
| 3 | `uv run python scripts/03_match_crashes.py` | crash→segment matches, match-rate report, QA sample |
| 4 | `uv run python scripts/04_build_features.py` | features, labels, splits |
| 5 | `uv run python scripts/05_train_baselines.py` | naive + LightGBM baselines (cross-fitted over municipalities + Princeton) |
| 6 | `uv run python scripts/06_train_gnn.py` | GraphSAGE + no-graph MLP ablation, same protocol |
| 7 | `uv run python scripts/07_backtest.py` | backtest + graph-vs-baseline tables with CIs |
| 8 | `uv run python scripts/08_make_maps.py` | Princeton three-tier map, GeoPackage, QGIS project |

Stages 4–8 take `--variant` (see `variants` in `configs/default.yaml`). `B_fixed` is the default: state, county and interstate roads, crashes placed by route/milepost or coordinates, with repaired labels. `A_fixed` adds crashes placed from street and cross-street text. `B` and `A_inscope` are the versions before the label repair, kept for disclosure only: their zero-history results are coding artifacts (see `docs/data-notes.md`, 2026-12-02). Each variant writes to its own `data/processed/<variant>/` and `outputs/*/<variant>/` folders. `07_backtest.py --report-only` redraws figures from saved tables.

## Data and privacy

Public data only: NJDOT crash records and the NJDOT Roadway Network, plus public boundary layers. Raw crash records are never committed, and person-level fields (driver, occupant, vehicle identifiers) are never loaded. Sources and terms are logged in [`docs/data-notes.md`](docs/data-notes.md).

## Limitations

- Labels and evaluation cover only state, county and interstate roads: local-street crash locations are mostly missing before 2020. Local streets appear only as a descriptive 2020–2023 layer.
- Princeton's crash counts are too sparse for per-segment statistical claims.
- The road network is a recent snapshot applied to 2001–2023 crashes; 2019 is missing (no raw file published).
- AADT is missing on 91% of segments (filled by functional class, with a missing flag); the public layer has no speed limit, lane or signal data.
- The model comparisons were run after the label repairs (post hoc); the earlier variants `B` and `A_inscope` are disclosed in `docs/data-notes.md`.
- Structural similarity is not causation. The output is a screening aid for engineers to verify in the field, not a verdict on any street.
