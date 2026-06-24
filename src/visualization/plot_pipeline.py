"""
Figure 1: Experimental Pipeline.

Flow diagram showing SMILES -> RDKit descriptors -> preprocessing -> transformation -> XGBoost -> metrics.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from src.visualization.style import apply_style, save_figure, ensure_output_dirs


def plot_pipeline():
    """Generate experimental pipeline flow diagram."""
    apply_style()
    ensure_output_dirs()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("Figure 1. Experimental Pipeline", fontweight="bold", pad=10)

    # Main process boxes
    boxes = [
        (1, 5, "SMILES", "#e8f4fd", "#1f77b4"),
        (3, 5, "RDKit\nDescriptors", "#e8f4fd", "#1f77b4"),
        (5, 5, "Fold-wise\nPreprocessing", "#fff3e0", "#ff7f0e"),
        (7.5, 5, "Descriptor\nTransformation", "#f3e5f5", "#9467bd"),
        (7.5, 2.5, "XGBoost\nRegression", "#e8f5e9", "#2ca02c"),
        (5, 2.5, "RMSE / MAE / R\u00b2", "#fce4ec", "#d62728"),
    ]

    for x, y, text, fc, ec in boxes:
        ax.text(
            x, y, text, ha="center", va="center", fontsize=9 if y == 5 else 10,
            fontweight="bold" if text in ("SMILES", "RMSE / MAE / R\u00b2") else "normal",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=fc, edgecolor=ec, linewidth=1.5),
        )

    # Arrows
    arrow_props = dict(arrowstyle="-|>", color="black", lw=1.5)
    arrows = [
        (1.6, 5, 2.4, 5),
        (3.6, 5, 4.4, 5),
        (5.6, 5, 6.9, 5),
        (7.5, 4.5, 7.5, 3.1),
        (6.9, 2.5, 5.6, 2.5),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=arrow_props)

    # Sub-methods under transformation
    methods_small = ["Original", "PCA", "SVD", "UMAP", "Autoencoders"]
    for i, m in enumerate(methods_small):
        y = 4.3 - i * 0.35
        ax.text(7.5, y, m, ha="center", va="center", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#f3e5f5",
                          edgecolor="#b0b0b0", linewidth=0.5))

    fig.tight_layout()
    save_figure(fig, "fig01_experimental_pipeline")
    return fig


if __name__ == "__main__":
    plot_pipeline()
