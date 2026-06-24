"""
Figure 10: Strict Acceptability Heatmap.

Heatmap showing number of strict-acceptable configurations per endpoint x method.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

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


def plot_acceptability_heatmap():
    """Generate strict acceptability heatmap."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()

    accept_count = (
        compressed.groupby(["target_column", "method"])["acceptable_strict"]
        .sum()
        .reset_index()
    )
    accept_count["endpoint_short"] = accept_count["target_column"].map(short_endpoint)
    accept_count["method_label"] = accept_count["method"].map(DISPLAY_NAMES)

    pivot = accept_count.pivot(
        index="target_column", columns="method", values="acceptable_strict"
    )
    pivot = pivot.reindex(index=ENDPOINT_ORDER, columns=COMPRESSED_METHODS, fill_value=0)
    pivot.index = [short_endpoint(ep) for ep in pivot.index]
    pivot.columns = [DISPLAY_NAMES.get(m, m) for m in pivot.columns]

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(
        pivot, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
        ax=ax, cbar_kws={"label": "Strict acceptable configs"},
    )
    ax.set_title(
        "Figure 10. Strict Acceptability Heatmap (Configurations Meeting Thresholds)",
        fontweight="bold",
    )
    ax.set_ylabel("")
    ax.set_xlabel("")

    fig.tight_layout()
    save_figure(fig, "fig10_strict_acceptability_heatmap")
    return fig


if __name__ == "__main__":
    plot_acceptability_heatmap()
