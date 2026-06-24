"""
Run all paper figure generation scripts.

Usage:
    python -m src.visualization.run_all

Or run individual figures:
    python -m src.visualization.plot_pipeline
    python -m src.visualization.plot_baseline
    ...
"""

from __future__ import annotations

import sys
import traceback

from src.visualization.style import apply_style, ensure_output_dirs
from src.visualization.generate_reports import generate_reports

# Import all figure modules
from src.visualization.plot_pipeline import plot_pipeline
from src.visualization.plot_baseline import plot_baseline
from src.visualization.plot_best_methods import plot_best_compressed, plot_top3
from src.visualization.plot_compression_performance import (
    plot_rmse_vs_components,
    plot_r2_vs_components,
    plot_mae_vs_components,
)
from src.visualization.plot_method_summary import plot_method_summary
from src.visualization.plot_runtime_comparison import (
    plot_runtime_by_method,
    plot_runtime_vs_components,
)
from src.visualization.plot_acceptability import plot_acceptability_heatmap
from src.visualization.plot_embeddings import (
    plot_tsne_original,
    plot_tsne_symlog,
    plot_tsne_symlog_std,
    plot_pca2d_comparison,
)
from src.visualization.plot_explained_variance import plot_explained_variance
from src.visualization.plot_ae_reconstruction import plot_ae_reconstruction
from src.visualization.plot_ranking import plot_ranking_heatmap
from src.visualization.plot_pareto import plot_pareto
from src.visualization.plot_summary_panel import plot_summary_panel


FIGURE_REGISTRY = [
    ("fig01_experimental_pipeline", plot_pipeline),
    ("fig02_original_baseline_by_endpoint", plot_baseline),
    ("fig03_best_compressed_per_endpoint", plot_best_compressed),
    ("fig04_top3_compressed_configs", plot_top3),
    ("fig05_rmse_increase_vs_components", plot_rmse_vs_components),
    ("fig06_r2_retained_vs_components", plot_r2_vs_components),
    ("fig07_mae_increase_vs_components", plot_mae_vs_components),
    ("fig08_method_level_summary", plot_method_summary),
    ("fig09_runtime_by_method", plot_runtime_by_method),
    ("fig09b_runtime_vs_components", plot_runtime_vs_components),
    ("fig10_strict_acceptability_heatmap", plot_acceptability_heatmap),
    ("fig11_tsne_original_descriptors", plot_tsne_original),
    ("fig12_tsne_symlog_descriptors", plot_tsne_symlog),
    ("fig13_tsne_symlog_standardized_descriptors", plot_tsne_symlog_std),
    ("fig14_pca2d_preprocessing_comparison", plot_pca2d_comparison),
    ("fig15_explained_variance_pca_svd", plot_explained_variance),
    ("fig16_ae_reconstruction_vs_prediction", plot_ae_reconstruction),
    # fig17 skipped — no predictions.csv files
    ("fig18_method_ranking_heatmap", plot_ranking_heatmap),
    ("fig19_pareto_compression_vs_performance", plot_pareto),
    ("fig20_main_summary_panel", plot_summary_panel),
]


def main():
    """Run all figure generators and produce reports."""
    print("=" * 60)
    print("Paper Figure Generation Pipeline")
    print("=" * 60)

    apply_style()
    ensure_output_dirs()

    figures_generated: list[str] = []
    figures_skipped: list[tuple[str, str]] = []

    for name, func in FIGURE_REGISTRY:
        print(f"\n--- {name} ---")
        try:
            result = func()
            if result is None:
                figures_skipped.append((name, "Function returned None (no data)"))
            else:
                figures_generated.append(name)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            figures_skipped.append((name, str(e)))

    # fig17 is always skipped
    figures_skipped.append(("fig17_predictions", "No predictions.csv files available"))

    print(f"\n{'=' * 60}")
    print(f"Generated: {len(figures_generated)}")
    print(f"Skipped:   {len(figures_skipped)}")
    print(f"{'=' * 60}")

    print("\n--- Generating reports ---")
    generate_reports(figures_generated, figures_skipped)

    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
