"""
Figure 20: Final Main Summary Panel.

4-panel summary: A best compressed, B RMSE vs comps, C R² vs comps, D avg degradation.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    short_endpoint,
    METHOD_COLORS,
    DISPLAY_NAMES,
    COMPRESSED_METHODS,
    COMPONENT_ORDER,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_summary_panel():
    """Generate final main summary panel."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()
    compressed["n_components"] = compressed["n_components"].astype(int)

    # Best per endpoint
    best = compressed.loc[
        compressed.groupby("target_column")["rmse_mean"].idxmin()
    ]

    # Method-level avg (best per endpoint per method)
    method_best = compressed.loc[
        compressed.groupby(["target_column", "method"])["rmse_mean"].idxmin()
    ]
    method_avg = method_best.groupby("method").agg(
        avg_rmse_increase=("rmse_increase_pct", "mean"),
        avg_r2_retained=("r2_retained_pct", "mean"),
    ).reset_index()
    method_avg = method_avg[method_avg["method"].isin(COMPRESSED_METHODS)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Panel A: Best compressed per endpoint
    ax = axes[0, 0]
    ax.barh(
        range(len(best)),
        best["rmse_increase_pct"].values,
        color=[METHOD_COLORS.get(m, "gray") for m in best["method"]],
        edgecolor="black", linewidth=0.6,
    )
    ax.set_yticks(range(len(best)))
    ax.set_yticklabels([
        f"{DISPLAY_NAMES.get(m, m)} ({int(c)}D)\n{short_endpoint(ep)}"
        for m, c, ep in zip(
            best["method"], best["n_components"], best["target_column"]
        )
    ], fontsize=7)
    ax.set_xlabel("RMSE increase (%) \u2193")
    ax.set_title("A. Best compressed method per endpoint", fontweight="bold", fontsize=9)

    # Panel B: RMSE increase vs components
    ax = axes[0, 1]
    for method in COMPRESSED_METHODS:
        m_data = compressed[compressed["method"] == method].sort_values("n_components")
        if len(m_data) > 0:
            avg_by_comp = m_data.groupby("n_components")["rmse_increase_pct"].mean()
            ax.plot(
                avg_by_comp.index, avg_by_comp.values,
                marker="o", markersize=4,
                color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                linewidth=1.4,
            )
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(COMPONENT_ORDER)
    ax.set_xticklabels([str(c) for c in COMPONENT_ORDER], fontsize=7)
    ax.set_xlabel("Components")
    ax.set_ylabel("Avg RMSE increase (%)")
    ax.set_title(
        "B. RMSE increase vs components (avg across endpoints)",
        fontweight="bold", fontsize=9,
    )

    # Panel C: R² retained vs components
    ax = axes[1, 0]
    for method in COMPRESSED_METHODS:
        m_data = compressed[compressed["method"] == method].sort_values("n_components")
        if len(m_data) > 0:
            avg_by_comp = m_data.groupby("n_components")["r2_retained_pct"].mean()
            ax.plot(
                avg_by_comp.index, avg_by_comp.values,
                marker="o", markersize=4,
                color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                linewidth=1.4,
            )
    ax.axhline(y=100, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xscale("log", base=2)
    ax.set_xticks(COMPONENT_ORDER)
    ax.set_xticklabels([str(c) for c in COMPONENT_ORDER], fontsize=7)
    ax.set_xlabel("Components")
    ax.set_ylabel("Avg R\u00b2 retained (%)")
    ax.set_title(
        "C. R\u00b2 retained vs components (avg across endpoints)",
        fontweight="bold", fontsize=9,
    )

    # Panel D: Method avg degradation
    ax = axes[1, 1]
    colors = [METHOD_COLORS[m] for m in method_avg["method"]]
    labels = [DISPLAY_NAMES[m] for m in method_avg["method"]]
    ax.barh(
        range(len(method_avg)),
        method_avg["avg_rmse_increase"].values,
        color=colors, edgecolor="black", linewidth=0.5,
    )
    ax.set_yticks(range(len(method_avg)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Avg RMSE increase (%)")
    ax.set_title("D. Method-level average degradation", fontweight="bold", fontsize=9)
    ax.invert_xaxis()

    fig.suptitle("Figure 20. Main Summary Panel", fontweight="bold", fontsize=12, y=1.01)
    fig.tight_layout()
    save_figure(fig, "fig20_main_summary_panel")
    return fig


if __name__ == "__main__":
    plot_summary_panel()
