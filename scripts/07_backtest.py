"""Stage 7: evaluate the temporal backtest and the graph-vs-baseline comparison, with blocked-bootstrap CIs.

Reads every data/processed/predictions_*.parquet. Writes outputs/tables/backtest_metrics.csv,
outputs/tables/backtest_paired.csv, and figures in outputs/figures/.
Usage: uv run python scripts/07_backtest.py
"""

import pandas as pd

from emerging_risk import paths
from emerging_risk.config import log_run
from emerging_risk.eval import backtest
from emerging_risk.eval.bootstrap import grid_blocks
from emerging_risk.pipeline import args_and_config, load_inputs
from emerging_risk.viz import maps


def report(metrics: pd.DataFrame, paired: pd.DataFrame) -> None:
    """Figures and console tables. The original "elevated" outcome and the post hoc low-history
    outcome are kept apart so they are never mixed in one figure."""
    orig = metrics[metrics["outcome"] == "elevated"]
    pre = metrics[(metrics["outcome"] != "elevated") & (metrics["population"] == "mercer_backtest")]
    for m in ["p@20", "p@50", "pr_auc"]:
        tag = m.replace("@", "at")
        maps.metric_plot(orig, m, paths.FIGURES / f"backtest_{tag}",
                         f"Backtest {m}: 2001-2015 structure vs 2016-2023 elevated crash density (95% blocked-bootstrap CI)")
        if len(pre):
            maps.metric_plot(pre, m, paths.FIGURES / f"posthoc_{tag}",
                             f"Post hoc low-history test, {m}: positive = 2+ crashes 2016-2023, Mercer (95% blocked-bootstrap CI)")
    cols = ["population", "subset", "outcome", "comparison", "metric", "point", "lo", "hi", "ci_excludes_zero"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for title, tab in (("Original outcome (elevated)", orig),
                           ("POST HOC low-history outcome (2+ eval crashes)", metrics[metrics["outcome"] != "elevated"])):
            print(f"\n== {title}")
            show = tab[tab["metric"].isin(["p@20", "p@50", "pr_auc", "base_rate"])]
            print(show.pivot_table(index=["population", "subset", "model"], columns="metric", values="point").round(3))
        print("\nPaired differences (gnn - other), 95% CI:")
        print(paired[paired["metric"].isin(["p@50", "pr_auc"])][cols].round(3).to_string(index=False))


def main() -> None:
    a, cfg = args_and_config(__doc__, extra=lambda ap: ap.add_argument(
        "--report-only", action="store_true", help="redraw figures and tables from the saved CSVs without recomputing"))
    if a.report_only:
        report(pd.read_csv(paths.TABLES / "backtest_metrics.csv"), pd.read_csv(paths.TABLES / "backtest_paired.csv"))
        return
    inp = load_inputs()
    files = sorted(paths.PROCESSED.glob("predictions_*.parquet"))
    if not files:
        raise SystemExit("no predictions found; run stages 5/6 first")
    pred = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    b = cfg["eval"]["bootstrap"]
    blocks = grid_blocks(inp.segments.geometry.values, b["cell_ft"]) if b["block"] == "grid" else pd.factorize(inp.muni)[0]

    tables, diffs = [], []
    for pop, sel in (("mercer_backtest", pred["fold"] != "princeton"), ("princeton", pred["fold"] == "princeton")):
        t, d = backtest.evaluate(pred[sel], inp, cfg, pop, blocks)
        tables.append(t)
        diffs.append(d)
    metrics = pd.concat(tables, ignore_index=True)
    paired = pd.concat(diffs, ignore_index=True)
    metrics.to_csv(paths.TABLES / "backtest_metrics.csv", index=False)
    paired.to_csv(paths.TABLES / "backtest_paired.csv", index=False)

    # Per-seed Mercer PR-AUC: the bootstrap resamples segments only, so seed variation is shown apart.
    mercer = pred[pred["fold"] != "princeton"]
    if mercer["seed"].nunique() > 1:
        quick = {**cfg, "eval": {**cfg["eval"], "bootstrap": {**b, "n": 2}}}
        per = []
        for s in sorted(mercer["seed"].unique()):
            t, _ = backtest.evaluate(mercer[mercer["seed"] == s], inp, quick, "mercer_backtest", blocks)
            per.append(t.loc[t["metric"] == "pr_auc", ["subset", "outcome", "model", "point", "n_segments", "n_elevated"]].assign(seed=s))
        pd.concat(per).to_csv(paths.TABLES / "backtest_by_seed.csv", index=False)
    report(metrics, paired)
    print("\nPrinceton has few segments and few crashes: treat its intervals as wide and its results as indicative only.")
    log_run("backtest", cfg, {"n_metric_rows": len(metrics)}, files)


if __name__ == "__main__":
    main()
