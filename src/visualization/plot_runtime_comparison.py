"""
Figures 9–9b: Runtime Comparison.

Barplot of runtime by method and line plot of runtime vs components.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    METHOD_COLORS,
    DISPLAY_NAMES,
    COMPRESSED_METHODS,
    COMPONENT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_runtime_by_method():
    """Figure 9: Runtime comparison across methods."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()

    best = compressed.loc[
        compressed.groupby(["target_column", "method"])["rmse_mean"].idxmin()
    ]

    runtime = best.groupby("method").agg(
        avg_fit=("fit_time_mean", "mean"),
        avg_predict=("predict_time_mean", "mean"),
        avg_total=("total_time_mean", "mean"),
    ).reset_index()

    runtime = runtime[runtime["method"].isin(COMPRESSED_METHODS)].copy()
    runtime["method_label"] = runtime["method"].map(DISPLAY_NAMES)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [
        ("avg_fit", "Fit time (s)"),
        ("avg_predict", "Predict time (s)"),
        ("avg_total", "Total time (s)"),
    ]

    for ax, (col, label) in zip(axes, panels):
        colors = [METHOD_COLORS[m] for m in runtime["method"]]
        ax.barh(range(len(runtime)), runtime[col].values,
                color=colors, edgecolor="black", linewidth=0.5)
        ax.set_yticks(range(len(runtime)))
        ax.set_yticklabels(runtime["method_label"], fontsize=7)
        ax.set_xlabel(label, fontsize=8)

    fig.suptitle(
        "Figure 9. Runtime Comparison Across Methods (Best per Endpoint)",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig09_runtime_by_method")
    return fig


def plot_runtime_vs_components():
    """Figure 9b: Runtime vs number of components."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()
    compressed["n_components"] = compressed["n_components"].astype(int)

    avg_runtime = compressed.groupby(["method", "n_components"]).agg(
        avg_total=("total_time_mean", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(7, 4))
    for method in COMPRESSED_METHODS:
        m_data = avg_runtime[avg_runtime["method"] == method].sort_values("n_components")
        if len(m_data) > 0:
            ax.plot(
                m_data["n_components"], m_data["avg_total"],
                marker="o", markersize=5, linewidth=1.6,
                color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
            )

    ax.set_xscale("log", base=2)
    ax.set_xticks(COMPONENT_ORDER)
    ax.set_xticklabels([str(c) for c in COMPONENT_ORDER])
    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Avg Total Time (s)")
    ax.legend(fontsize=7, loc="upper left", frameon=True)
    ax.set_title(
        "Figure 9b. Runtime vs Components (Averaged Across Endpoints)",
        fontweight="bold",
    )

    fig.tight_layout()
    save_figure(fig, "fig09b_runtime_vs_components")
    return fig


if __name__ == "__main__":
    plot_runtime_by_method()
    plot_runtime_vs_components()
