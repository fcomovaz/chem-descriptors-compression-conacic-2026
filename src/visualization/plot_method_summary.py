"""
Figure 8: Method-Level Summary.

Multi-panel summary: avg RMSE increase, avg R² retained, endpoint wins, avg best components.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    METHOD_COLORS,
    DISPLAY_NAMES,
    COMPRESSED_METHODS,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_method_summary():
    """Generate method-level summary figure."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()

    # Best per endpoint per method
    best = compressed.loc[
        compressed.groupby(["target_column", "method"])["rmse_mean"].idxmin()
    ]

    summary = best.groupby("method").agg(
        avg_rmse_increase=("rmse_increase_pct", "mean"),
        avg_r2_retained=("r2_retained_pct", "mean"),
        n_wins=("target_column", lambda x: 0),
        avg_best_components=("n_components", "mean"),
    ).reset_index()

    # Count wins (best per endpoint)
    for ep in ENDPOINT_ORDER:
        ep_data = best[best["target_column"] == ep]
        if len(ep_data) > 0:
            winner = ep_data.loc[ep_data["rmse_increase_pct"].idxmin(), "method"]
            summary.loc[summary["method"] == winner, "n_wins"] += 1

    summary = summary[summary["method"].isin(COMPRESSED_METHODS)].copy()
    summary["method_label"] = summary["method"].map(DISPLAY_NAMES)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    panels = [
        ("avg_rmse_increase", "Avg RMSE\nincrease (%)", True),
        ("avg_r2_retained", "Avg R\u00b2\nretained (%)", True),
        ("n_wins", "Endpoint\nwins", True),
        ("avg_best_components", "Avg best\ncomponents", True),
    ]

    for ax, (col, label, lower_better) in zip(axes, panels):
        vals = summary[col].values
        colors = [METHOD_COLORS[m] for m in summary["method"]]
        ax.barh(range(len(summary)), vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(summary)))
        ax.set_yticklabels(summary["method_label"], fontsize=7)
        ax.set_xlabel(label, fontsize=8)
        if col == "avg_rmse_increase":
            ax.invert_xaxis()

    fig.suptitle("Figure 8. Method-Level Summary", fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig08_method_level_summary")
    return fig


if __name__ == "__main__":
    plot_method_summary()
