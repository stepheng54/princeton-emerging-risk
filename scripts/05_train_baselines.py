"""Stage 5: naive + LightGBM baselines, cross-fitted over Mercer municipalities and scored on Princeton.

Gives the first full-pipeline result and lets stage 8 draw a first (baseline) Princeton map early.
Writes data/processed/predictions_baselines.parquet.
Usage: uv run python scripts/05_train_baselines.py
"""

import pandas as pd

from emerging_risk import paths
from emerging_risk.config import log_run
from emerging_risk.eval import backtest
from emerging_risk.pipeline import args_and_config, load_inputs

MODELS = ("gbm", "persistence", "exposure_only")


def main() -> None:
    _, cfg = args_and_config(__doc__)
    inp = load_inputs()
    print("Mercer leave-one-municipality-out backtest:")
    seeds = cfg["variants"][cfg["label_variant"]].get("mercer_seeds", [cfg["seed"]])
    bt = pd.concat([backtest.mercer_backtest(inp, cfg, seed=s, models=MODELS) for s in seeds], ignore_index=True)
    print("Princeton:")
    pr = backtest.princeton_scores(inp, cfg, cfg["models"]["ensemble_seeds"], models=MODELS)
    out = paths.PROCESSED / "predictions_baselines.parquet"
    pd.concat([bt, pr], ignore_index=True).to_parquet(out, index=False)
    log_run("baselines", cfg, {"rows": len(bt) + len(pr)}, [paths.FEATURES, paths.LABELS, paths.SPLITS])
    print(f"wrote {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
