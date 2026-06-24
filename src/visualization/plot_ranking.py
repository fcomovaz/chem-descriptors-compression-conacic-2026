"""
Figure 18: Method Ranking Heatmap.

Heatmap of method rankings by RMSE increase % per endpoint.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    short_endpoint,
    DISPLAY_NAMES,
    COMPRESSED_METHODS,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_ranking_heatmap():
    """Generate method ranking heatmap."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()

    # Best per endpoint per method
    best = compressed.loc[
        compressed.groupby(["target_column", "method"])["rmse_increase_pct"].idxmin()
    ]

    # Rank per endpoint (lower = better)
    best["rank"] = best.groupby("target_column")["rmse_increase_pct"].rank(
        method="min"
    ).astype(int)

    pivot = best.pivot(index="target_column", columns="method", values="rank")
    pivot = pivot.reindex(index=ENDPOINT_ORDER, columns=COMPRESSED_METHODS)
    pivot.index = [short_endpoint(ep) for ep in pivot.index]
    pivot.columns = [DISPLAY_NAMES.get(m, m) for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(
        pivot, annot=True, fmt=".0f", cmap="RdYlGn_r", linewidths=0.5,
        ax=ax, vmin=1, vmax=len(COMPRESSED_METHODS),
        cbar_kws={"label": "Rank (1 = best)"},
    )
    ax.set_title(
        "Figure 18. Method Ranking Heatmap (by Best RMSE Increase per Endpoint)",
        fontweight="bold",
    )
    ax.set_ylabel("")
    ax.set_xlabel("")

    fig.tight_layout()
    save_figure(fig, "fig18_method_ranking_heatmap")
    return fig


if __name__ == "__main__":
    plot_ranking_heatmap()
