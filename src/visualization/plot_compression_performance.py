"""
Figures 5–7: Compression–Performance Trade-Off.

Line plots showing RMSE/R²/MAE vs number of components, faceted by endpoint.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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


def _plot_tradeoff(y_col: str, y_label: str, title: str, filename: str,
                   ref_line: float = None, ref_style: str = "--"):
    """Generic trade-off plot generator."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()
    compressed["n_components"] = compressed["n_components"].astype(int)
    compressed["endpoint_short"] = compressed["target_column"].map(short_endpoint)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    for ax, ep in zip(axes, ENDPOINT_ORDER):
        ep_data = compressed[compressed["target_column"] == ep]
        for method in COMPRESSED_METHODS:
            m_data = ep_data[ep_data["method"] == method].sort_values("n_components")
            if len(m_data) > 0:
                ax.plot(
                    m_data["n_components"], m_data[y_col],
                    marker="o", markersize=4, linewidth=1.4,
                    color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                )
        if ref_line is not None:
            ax.axhline(y=ref_line, color="black", linewidth=0.8, linestyle=ref_style)
        ax.set_xscale("log", base=2)
        ax.set_xticks(COMPONENT_ORDER)
        ax.set_xticklabels([str(c) for c in COMPONENT_ORDER], fontsize=7)
        ax.set_xlabel("Components")
        ax.set_title(short_endpoint(ep), fontweight="bold", fontsize=8)

    axes[0].set_ylabel(y_label)
    handles = [
        mpatches.Patch(color=METHOD_COLORS[m], label=DISPLAY_NAMES[m])
        for m in COMPRESSED_METHODS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=True)

    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    save_figure(fig, filename)
    return fig


def plot_rmse_vs_components():
    """Figure 5: RMSE increase vs components."""
    return _plot_tradeoff(
        y_col="rmse_increase_pct",
        y_label="RMSE increase (%) \u2193",
        title="Figure 5. Compression–Performance Trade-Off: RMSE Increase vs Components",
        filename="fig05_rmse_increase_vs_components",
        ref_line=0,
    )


def plot_r2_vs_components():
    """Figure 6: R² retained vs components."""
    return _plot_tradeoff(
        y_col="r2_retained_pct",
        y_label="R\u00b2 retained (%) \u2191",
        title="Figure 6. Predictive Signal Retained: R\u00b2 Retained vs Components",
        filename="fig06_r2_retained_vs_components",
        ref_line=100,
        ref_style="--",
    )


def plot_mae_vs_components():
    """Figure 7: MAE increase vs components."""
    return _plot_tradeoff(
        y_col="mae_increase_pct",
        y_label="MAE increase (%) \u2193",
        title="Figure 7. MAE Increase vs Components",
        filename="fig07_mae_increase_vs_components",
        ref_line=0,
    )


if __name__ == "__main__":
    plot_rmse_vs_components()
    plot_r2_vs_components()
    plot_mae_vs_components()
