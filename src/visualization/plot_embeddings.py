"""
Figures 11–14: Embedding Visualizations.

t-SNE (raw, symlog, symlog+std) and PCA 2D preprocessing comparison.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from src.visualization.style import (
    apply_style,
    save_figure,
    ensure_output_dirs,
)
from src.visualization.data_loader import load_descriptors, prepare_descriptor_matrix


def _run_tsne(X, perplexity=None):
    """Run t-SNE with sensible defaults."""
    if perplexity is None:
        perplexity = min(30, max(5, X.shape[0] // 20))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        random_state=42,
        n_iter=1000,
    )
    return tsne.fit_transform(X)


def plot_tsne_original():
    """Figure 11: t-SNE of original descriptors (raw)."""
    apply_style()
    ensure_output_dirs()

    desc, feature_cols = load_descriptors()
    X_raw, idx = prepare_descriptor_matrix(desc, feature_cols)
    X_emb = _run_tsne(X_raw)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X_emb[:, 0], X_emb[:, 1], s=3, alpha=0.5, c="#1f77b4", edgecolors="none")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Figure 11. t-SNE of Original RDKit Descriptors (Raw)", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    save_figure(fig, "fig11_tsne_original_descriptors")
    return fig


def plot_tsne_symlog():
    """Figure 12: t-SNE after symlog preprocessing."""
    apply_style()
    ensure_output_dirs()

    desc, feature_cols = load_descriptors()
    X_raw, idx = prepare_descriptor_matrix(desc, feature_cols)
    X_symlog = np.sign(X_raw) * np.log1p(np.abs(X_raw))
    X_emb = _run_tsne(X_symlog)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X_emb[:, 0], X_emb[:, 1], s=3, alpha=0.5, c="#ff7f0e", edgecolors="none")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Figure 12. t-SNE after Symlog Preprocessing", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    save_figure(fig, "fig12_tsne_symlog_descriptors")
    return fig


def plot_tsne_symlog_std():
    """Figure 13: t-SNE after symlog + standardization."""
    apply_style()
    ensure_output_dirs()

    desc, feature_cols = load_descriptors()
    X_raw, idx = prepare_descriptor_matrix(desc, feature_cols)
    X_symlog = np.sign(X_raw) * np.log1p(np.abs(X_raw))
    X_std = StandardScaler().fit_transform(X_symlog)
    X_emb = _run_tsne(X_std)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(X_emb[:, 0], X_emb[:, 1], s=3, alpha=0.5, c="#2ca02c", edgecolors="none")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.set_title("Figure 13. t-SNE after Symlog + Standardization", fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    save_figure(fig, "fig13_tsne_symlog_standardized_descriptors")
    return fig


def plot_pca2d_comparison():
    """Figure 14: PCA 2D projection under three preprocessing schemes."""
    apply_style()
    ensure_output_dirs()

    desc, feature_cols = load_descriptors()
    X_raw, idx = prepare_descriptor_matrix(desc, feature_cols)
    X_symlog = np.sign(X_raw) * np.log1p(np.abs(X_raw))
    X_symlog_std = StandardScaler().fit_transform(X_symlog)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    datasets = [
        ("Raw descriptors", X_raw, "#1f77b4"),
        ("Symlog transformed", X_symlog, "#ff7f0e"),
        ("Symlog + Standardized", X_symlog_std, "#2ca02c"),
    ]

    for ax, (title, X, color) in zip(axes, datasets):
        pca = PCA(n_components=2, random_state=42)
        X2d = pca.fit_transform(X)
        ax.scatter(X2d[:, 0], X2d[:, 1], s=3, alpha=0.5, c=color, edgecolors="none")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Figure 14. PCA 2D Projection: Preprocessing Comparison",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    save_figure(fig, "fig14_pca2d_preprocessing_comparison")
    return fig


if __name__ == "__main__":
    plot_tsne_original()
    plot_tsne_symlog()
    plot_tsne_symlog_std()
    plot_pca2d_comparison()
