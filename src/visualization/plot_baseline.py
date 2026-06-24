"""
Figure 2: Original Baseline by Endpoint.

Barplot of original RDKit descriptor baseline performance with std error bars.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    short_endpoint,
    endpoint_palette,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_metrics


def plot_baseline():
    """Generate original baseline barplot."""
    apply_style()
    ensure_output_dirs()

    df = load_metrics()
    orig = df[df["method"] == "original"].copy()
    orig["endpoint_short"] = orig["target_column"].map(short_endpoint)
    palette = endpoint_palette()

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    metrics = [
        ("rmse_mean", "rmse_std", "RMSE \u2193"),
        ("mae_mean", "mae_std", "MAE \u2193"),
        ("r2_mean", "r2_std", "R\u00b2 \u2191"),
    ]

    for ax, (val_col, std_col, label) in zip(axes, metrics):
        ax.bar(
            range(len(orig)),
            orig[val_col].values,
            yerr=orig[std_col].values,
            capsize=4,
            color=[palette[ep] for ep in orig["target_column"]],
            edgecolor="black",
            linewidth=0.6,
        )
        ax.set_xticks(range(len(orig)))
        ax.set_xticklabels(
            [short_endpoint(ep) for ep in orig["target_column"]],
            rotation=25, ha="right", fontsize=7,
        )
        ax.set_ylabel(label)
        ax.set_title(label.split(" ")[0], fontweight="bold")

    fig.suptitle(
        "Figure 2. Original RDKit Descriptor Baseline by Endpoint",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig02_original_baseline_by_endpoint")
    return fig


if __name__ == "__main__":
    plot_baseline()
