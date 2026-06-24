"""
Shared style constants and configuration for paper figures.

All figures import from this module to ensure consistent styling.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths (reuse src.config.paths where possible)
# ---------------------------------------------------------------------------
from src.config.paths import (
    FIGURES_DIR,
    METRICS_DIR,
    REPORTS_DIR,
    ROOT_DIR,
)

PAPER_FIG_DIR = FIGURES_DIR / "paper"
RAW_DATA_DIR = ROOT_DIR / "data" / "raw"

# ---------------------------------------------------------------------------
# Matplotlib rcParams
# ---------------------------------------------------------------------------
_rcParams = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "text.usetex": False,
}


def apply_style():
    """Apply paper style to matplotlib."""
    matplotlib.rcParams.update(_rcParams)
    sns.set_theme(style="whitegrid", context="paper")


# ---------------------------------------------------------------------------
# Method colors and display names
# ---------------------------------------------------------------------------
METHOD_COLORS = {
    "original": "#111111",
    "pca": "#1f77b4",
    "svd": "#2ca02c",
    "umap": "#d62728",
    "autoencoder_mlp": "#9467bd",
    "autoencoder_denoising": "#ff7f0e",
    "autoencoder_sparse": "#8c564b",
    "autoencoder_residual": "#17becf",
    "autoencoder_regularized": "#e377c2",
}

DISPLAY_NAMES = {
    "original": "Original",
    "pca": "PCA",
    "svd": "SVD",
    "umap": "UMAP",
    "autoencoder_mlp": "MLP AE",
    "autoencoder_denoising": "Denoising AE",
    "autoencoder_sparse": "Sparse AE",
    "autoencoder_residual": "Residual AE",
    "autoencoder_regularized": "Regularized AE",
}

# ---------------------------------------------------------------------------
# Component grid and endpoint mappings
# ---------------------------------------------------------------------------
COMPONENT_ORDER = [2, 4, 8, 16, 32, 64, 128]

ENDPOINT_SHORT = {
    "Absorption_Solubility_AqSolDB": "Solubility (AqSolDB)",
    "Distribution_PPBR_AZ": "PPBR (AZ)",
    "Excretion_Clearance_Microsome_AZ": "Clearance (Microsome)",
    "Toxicity_LD50_Zhu": "LD50 (Zhu)",
}

ENDPOINT_ORDER = [
    "Absorption_Solubility_AqSolDB",
    "Distribution_PPBR_AZ",
    "Excretion_Clearance_Microsome_AZ",
    "Toxicity_LD50_Zhu",
]

METHOD_ORDER = [
    "original",
    "pca",
    "svd",
    "umap",
    "autoencoder_mlp",
    "autoencoder_denoising",
    "autoencoder_sparse",
    "autoencoder_residual",
    "autoencoder_regularized",
]

COMPRESSED_METHODS = [m for m in METHOD_ORDER if m != "original"]

AE_METHODS = [m for m in COMPRESSED_METHODS if m.startswith("autoencoder")]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def short_endpoint(ep: str) -> str:
    """Return short display name for an endpoint."""
    return ENDPOINT_SHORT.get(ep, ep)


def endpoint_palette() -> dict:
    """Return endpoint-to-color mapping."""
    colors = sns.color_palette("Set2", n_colors=len(ENDPOINT_ORDER))
    return {ep: colors[i] for i, ep in enumerate(ENDPOINT_ORDER)}


def save_figure(fig, name: str):
    """Save figure to all formats (png, svg, pdf)."""
    for ext in ["png", "svg", "pdf"]:
        out_dir = PAPER_FIG_DIR / ext
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"  Saved: {name}")


def ensure_output_dirs():
    """Ensure all output directories exist."""
    for ext in ["png", "svg", "pdf"]:
        (PAPER_FIG_DIR / ext).mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
