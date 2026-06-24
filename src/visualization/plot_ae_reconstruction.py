"""
Figure 16: Autoencoder Reconstruction vs Predictive Performance.

Scatter plot of reconstruction loss vs RMSE increase %, faceted by endpoint.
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
    AE_METHODS,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_ae_reconstruction():
    """Generate AE reconstruction vs prediction scatter plot."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    ae_data = tol[
        (tol["method"].isin(AE_METHODS)) & (tol["n_components"].notna())
    ].copy()
    ae_data["endpoint_short"] = ae_data["target_column"].map(short_endpoint)
    ae_data["method_label"] = ae_data["method"].map(DISPLAY_NAMES)

    if ae_data["reconstruction_loss_mean"].isna().all():
        print("  SKIP fig16: No reconstruction loss data available")
        return None

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    for ax, ep in zip(axes, ENDPOINT_ORDER):
        ep_data = ae_data[ae_data["target_column"] == ep]
        for method in AE_METHODS:
            m_data = ep_data[ep_data["method"] == method]
            if len(m_data) > 0 and m_data["reconstruction_loss_mean"].notna().any():
                ax.scatter(
                    m_data["reconstruction_loss_mean"],
                    m_data["rmse_increase_pct"],
                    color=METHOD_COLORS[method], label=DISPLAY_NAMES[method],
                    s=30, alpha=0.7, edgecolors="black", linewidth=0.3,
                )
        ax.set_xlabel("Reconstruction loss")
        ax.set_ylabel("RMSE increase (%)")
        ax.set_title(short_endpoint(ep), fontweight="bold", fontsize=8)

    handles = [
        mpatches.Patch(color=METHOD_COLORS[m], label=DISPLAY_NAMES[m])
        for m in AE_METHODS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=True)

    fig.suptitle(
        "Figure 16. Autoencoder Reconstruction Loss vs Predictive Performance",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout(rect=[0, 0.08, 1, 0.97])
    save_figure(fig, "fig16_ae_reconstruction_vs_prediction")
    return fig


if __name__ == "__main__":
    plot_ae_reconstruction()
