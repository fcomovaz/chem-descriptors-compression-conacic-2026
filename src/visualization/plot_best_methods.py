"""
Figures 3–4: Best Compressed Method and Top 3 Configurations per Endpoint.

Figure 3: Best compressed method per endpoint (2-panel: RMSE increase %, R² retained %).
Figure 4: Top 3 compressed configurations per endpoint (dotplot, faceted).
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
    short_endpoint,
    METHOD_COLORS,
    DISPLAY_NAMES,
    ENDPOINT_ORDER,
)
from src.visualization.data_loader import load_tolerance


def plot_best_compressed():
    """Figure 3: Best compressed method per endpoint."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[tol["method"] != "original"].copy()
    compressed["endpoint_short"] = compressed["target_column"].map(short_endpoint)

    best_per_ep = compressed.loc[
        compressed.groupby("target_column")["rmse_mean"].idxmin()
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Panel A: RMSE increase %
    ax = axes[0]
    ax.barh(
        range(len(best_per_ep)),
        best_per_ep["rmse_increase_pct"].values,
        color=[METHOD_COLORS.get(m, "gray") for m in best_per_ep["method"]],
        edgecolor="black", linewidth=0.6,
    )
    ax.set_yticks(range(len(best_per_ep)))
    ax.set_yticklabels([
        f"{DISPLAY_NAMES.get(m, m)} ({int(c)}D)\n{short_endpoint(ep)}"
        for m, c, ep in zip(
            best_per_ep["method"],
            best_per_ep["n_components"],
            best_per_ep["target_column"],
        )
    ], fontsize=7)
    ax.set_xlabel("RMSE increase (%) \u2193")
    ax.set_title("A. Best compressed: RMSE increase", fontweight="bold")
    ax.axvline(x=0, color="black", linewidth=0.5)

    # Panel B: R² retained %
    ax = axes[1]
    ax.barh(
        range(len(best_per_ep)),
        best_per_ep["r2_retained_pct"].values,
        color=[METHOD_COLORS.get(m, "gray") for m in best_per_ep["method"]],
        edgecolor="black", linewidth=0.6,
    )
    ax.set_yticks(range(len(best_per_ep)))
    ax.set_yticklabels([
        f"{DISPLAY_NAMES.get(m, m)} ({int(c)}D)\n{short_endpoint(ep)}"
        for m, c, ep in zip(
            best_per_ep["method"],
            best_per_ep["n_components"],
            best_per_ep["target_column"],
        )
    ], fontsize=7)
    ax.set_xlabel("R\u00b2 retained (%) \u2191")
    ax.set_title("B. Best compressed: R\u00b2 retained", fontweight="bold")
    ax.axvline(x=100, color="gray", linewidth=0.8, linestyle="--")

    fig.suptitle(
        "Figure 3. Best Compressed Method per Endpoint",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig03_best_compressed_per_endpoint")
    return fig


def plot_top3():
    """Figure 4: Top 3 compressed configurations per endpoint."""
    apply_style()
    ensure_output_dirs()

    tol = load_tolerance()
    compressed = tol[
        (tol["method"] != "original") & (tol["n_components"].notna())
    ].copy()
    compressed["endpoint_short"] = compressed["target_column"].map(short_endpoint)
    compressed["method_label"] = compressed["method"].map(DISPLAY_NAMES)

    top3_per_ep = (
        compressed.sort_values("rmse_increase_pct")
        .groupby("target_column")
        .head(3)
    )

    fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=False)

    for ax, ep in zip(axes, ENDPOINT_ORDER):
        ep_data = top3_per_ep[top3_per_ep["target_column"] == ep].sort_values(
            "rmse_increase_pct"
        )
        y_pos = range(len(ep_data))
        ax.barh(
            y_pos,
            ep_data["rmse_increase_pct"].values,
            color=[METHOD_COLORS.get(m, "gray") for m in ep_data["method"]],
            edgecolor="black", linewidth=0.5,
        )
        ax.set_yticks(list(y_pos))
        labels = [
            f"{DISPLAY_NAMES.get(m, m)}\n({int(c)}D)"
            for m, c in zip(ep_data["method"], ep_data["n_components"])
        ]
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel("RMSE increase (%)", fontsize=7)
        ax.set_title(short_endpoint(ep), fontweight="bold", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)

    fig.suptitle(
        "Figure 4. Top 3 Compressed Configurations per Endpoint",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig04_top3_compressed_configs")
    return fig


if __name__ == "__main__":
    plot_best_compressed()
    plot_top3()
