"""
Figure 15: PCA/SVD Explained Variance.

Line plot of explained variance ratio sum vs components, faceted by endpoint.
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
    COMPONENT_ORDER,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_explained_variance():
    """Generate PCA/SVD explained variance figure."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"].isin(["pca", "svd"])) & (tol["n_components"].notna())
    ].copy()
    compressed["n_components"] = compressed["n_components"].astype(int)
    compressed["endpoint_short"] = compressed["target_column"].map(short_endpoint)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)

    for ax, ep in zip(axes, ENDPOINT_ORDER):
        ep_data = compressed[compressed["target_column"] == ep]
        for method in ["pca", "svd"]:
            m_data = ep_data[ep_data["method"] == method].sort_values("n_components")
            if len(m_data) > 0:
                var_col = (
                    f"{method}_explained_variance_ratio_sum_mean"
                    if method == "pca"
                    else "svd_explained_variance_ratio_sum_mean"
                )
                if var_col in m_data.columns:
                    vals = m_data[var_col].values * 100
                    ax.plot(
                        m_data["n_components"], vals,
                        marker="o", markersize=5, linewidth=1.6,
                        color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                    )
        ax.set_xscale("log", base=2)
        ax.set_xticks(COMPONENT_ORDER)
        ax.set_xticklabels([str(c) for c in COMPONENT_ORDER], fontsize=7)
        ax.set_xlabel("Components")
        ax.set_title(short_endpoint(ep), fontweight="bold", fontsize=8)
        ax.set_ylim(0, 105)

    axes[0].set_ylabel("Explained variance (%)")
    handles = [
        mpatches.Patch(color=METHOD_COLORS[m], label=DISPLAY_NAMES[m])
        for m in ["pca", "svd"]
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=True)

    fig.suptitle(
        "Figure 15. PCA/SVD Explained Variance Ratio Sum",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    save_figure(fig, "fig15_explained_variance_pca_svd")
    return fig


if __name__ == "__main__":
    plot_explained_variance()
