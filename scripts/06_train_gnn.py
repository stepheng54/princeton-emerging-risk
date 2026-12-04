"""Stage 6: GraphSAGE (zero-inflated head) and its no-graph MLP ablation, same protocol as stage 5.

Writes data/processed/predictions_gnn.parquet.
Usage: uv run python scripts/06_train_gnn.py
"""

import pandas as pd

from emerging_risk import paths
from emerging_risk.config import log_run
from emerging_risk.eval import backtest
from emerging_risk.pipeline import args_and_config, load_inputs

MODELS = ("gnn", "mlp")


def main() -> None:
    _, cfg = args_and_config(__doc__)
    inp = load_inputs()
    print("Mercer leave-one-municipality-out backtest:")
    seeds = cfg["variants"][cfg["label_variant"]].get("mercer_seeds", [cfg["seed"]])
    bt = pd.concat([backtest.mercer_backtest(inp, cfg, seed=s, models=MODELS) for s in seeds], ignore_index=True)
    print("Princeton:")
    pr = backtest.princeton_scores(inp, cfg, cfg["models"]["ensemble_seeds"], models=MODELS)
    out = paths.PROCESSED / "predictions_gnn.parquet"
    pd.concat([bt, pr], ignore_index=True).to_parquet(out, index=False)
    log_run("gnn", cfg, {"rows": len(bt) + len(pr)}, [paths.FEATURES, paths.LABELS, paths.SPLITS])
    print(f"wrote {out.relative_to(paths.ROOT)}")


if __name__ == "__main__":
    main()
