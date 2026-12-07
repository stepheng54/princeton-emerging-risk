"""Static maps and figures (PNG + PDF). Titles use screening language (CLAUDE.md §3.6)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

TIER_STYLE = {
    "not_rated": {"color": "#e0e0e0", "linewidth": 0.4, "label": "Not rated (local street, ramp, or short segment)"},
    "low": {"color": "#bdbdbd", "linewidth": 0.6, "label": "Low (not flagged)"},
    "confirmed": {"color": "#d7301f", "linewidth": 2.2, "label": "Confirmed: elevated structural risk + crash history"},
    "emerging": {"color": "#fd8d3c", "linewidth": 2.2, "label": "Emerging: elevated structural risk, little history (verify in field)"},
}
CAVEAT = (
    "Screening aid, not a forecast. Model trained on Mercer County excluding Princeton; Princeton crash counts "
    "are small, so individual segments carry wide uncertainty. Not a statement that any street is dangerous."
)


def tier_map(gdf, boundary, out_stem: Path, title: str = "Princeton: segments with elevated structural crash risk") -> list[Path]:
    fig, ax = plt.subplots(figsize=(10, 10))
    boundary.boundary.plot(ax=ax, color="black", linewidth=0.8)
    for tier in ("not_rated", "low", "confirmed", "emerging"):
        sub = gdf[gdf["tier"] == tier]
        if len(sub):
            st = TIER_STYLE[tier]
            sub.plot(ax=ax, color=st["color"], linewidth=st["linewidth"], label=f"{st['label']} ({len(sub)})")
    hatch = gdf[gdf["tier"].isin(["confirmed", "emerging"]) & (gdf["confidence"] == "low")]
    if len(hatch):
        hatch.plot(ax=ax, color="white", linewidth=0.6, linestyle=":", label="Low model agreement")
    ax.set_title(title, fontsize=13)
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    ax.set_axis_off()
    fig.text(0.02, 0.01, CAVEAT, fontsize=7, wrap=True)
    out = []
    for ext in ("png", "pdf"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out


def metric_plot(table: pd.DataFrame, metric: str, out_stem: Path, title: str) -> list[Path]:
    """Point estimates with 95% CI bars per model, one panel per (population, subset)."""
    t = table[table["metric"] == metric]
    groups = list(t.groupby(["population", "subset"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.5 * len(groups), 3.8), squeeze=False)
    for ax, ((pop, sub), g) in zip(axes[0], groups):
        g = g.sort_values("point")
        ax.errorbar(g["point"], g["model"], xerr=[g["point"] - g["lo"], g["hi"] - g["point"]], fmt="o", capsize=3)
        base = g["n_elevated"].iloc[0] / max(g["n_segments"].iloc[0], 1)
        ax.axvline(base, color="grey", linestyle="--", linewidth=0.8, label="base rate")
        ax.set_title(f"{pop} / {sub}\n(n={g['n_segments'].iloc[0]}, positives={g['n_elevated'].iloc[0]})", fontsize=9)
        ax.set_xlabel(metric)
        ax.legend(fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out = []
    for ext in ("png", "pdf"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200, bbox_inches="tight")
        out.append(p)
    plt.close(fig)
    return out
