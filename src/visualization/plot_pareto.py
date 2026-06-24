"""
Figure 19: Pareto Plot.

Compression ratio vs RMSE increase %, with point size = R² retained.
"""

from __future__ import annotations

import numpy as np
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
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


# Original descriptor dimension (from molecules_descriptors.csv header)
N_ORIGINAL_DESCRIPTORS = 217


def plot_pareto():
    """Generate Pareto plot of compression vs performance."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()
    compressed["n_components"] = compressed["n_components"].astype(int)
    compressed["compression_ratio"] = compressed["n_components"] / N_ORIGINAL_DESCRIPTORS

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, ep in zip(axes, ENDPOINT_ORDER):
        ep_data = compressed[compressed["target_column"] == ep]
        for method in COMPRESSED_METHODS:
            m_data = ep_data[ep_data["method"] == method]
            if len(m_data) > 0:
                sizes = m_data["r2_retained_pct"].values
                sizes = np.clip(sizes / 5, 5, 100)
                ax.scatter(
                    m_data["compression_ratio"],
                    m_data["rmse_increase_pct"],
                    s=sizes, alpha=0.7,
                    color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                    edgecolors="black", linewidth=0.3,
                )
        ax.set_xlabel("Compression ratio (components / 217)")
        ax.set_ylabel("RMSE increase (%)")
        ax.set_title(short_endpoint(ep), fontweight="bold", fontsize=8)

    handles = [
        mpatches.Patch(color=METHOD_COLORS[m], label=DISPLAY_NAMES[m])
        for m in COMPRESSED_METHODS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=True)

    fig.suptitle(
        "Figure 19. Pareto Plot: Compression Ratio vs Performance Degradation",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    save_figure(fig, "fig19_pareto_compression_vs_performance")
    return fig


if __name__ == "__main__":
    plot_pareto()
