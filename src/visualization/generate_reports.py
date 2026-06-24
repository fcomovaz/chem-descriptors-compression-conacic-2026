"""
Report generation for paper figures.

Generates figure_manifest.csv, figure_manifest.md, paper_figures_report.md, figure_captions.md.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config.paths import REPORTS_DIR


CAPTIONS = {
    "fig01_experimental_pipeline": (
        "Figure 1. Experimental pipeline. SMILES strings are converted to RDKit molecular "
        "descriptors, preprocessed fold-wise, transformed using dimensionality reduction "
        "methods, and evaluated with XGBoost regression."
    ),
    "fig02_original_baseline_by_endpoint": (
        "Figure 2. Original RDKit descriptor baseline performance across ADMET endpoints. "
        "Error bars represent standard deviation across cross-validation folds. RMSE cannot "
        "be compared directly across endpoints due to different scales."
    ),
    "fig03_best_compressed_per_endpoint": (
        "Figure 3. Best compressed representation per endpoint selected by lowest RMSE. "
        "(A) RMSE increase relative to original baseline. (B) R² retained relative to "
        "original baseline."
    ),
    "fig04_top3_compressed_configs": (
        "Figure 4. Top 3 compressed configurations per endpoint ranked by RMSE increase "
        "percentage."
    ),
    "fig05_rmse_increase_vs_components": (
        "Figure 5. Compression–performance trade-off. RMSE increase relative to the original "
        "baseline is shown as a function of latent dimensionality. Linear methods preserve "
        "performance more reliably than UMAP."
    ),
    "fig06_r2_retained_vs_components": (
        "Figure 6. Predictive signal retained after descriptor compression. R² retained is "
        "the ratio of compressed-model R² to original-baseline R²."
    ),
    "fig07_mae_increase_vs_components": (
        "Figure 7. MAE increase relative to the original baseline as a function of latent "
        "dimensionality."
    ),
    "fig08_method_level_summary": (
        "Figure 8. Method-level summary across endpoints. SVD/PCA are strong baselines; "
        "UMAP performs worst."
    ),
    "fig09_runtime_by_method": (
        "Figure 9. Runtime comparison across descriptor compression methods using best "
        "configuration per endpoint."
    ),
    "fig09b_runtime_vs_components": (
        "Figure 9b. Runtime vs number of components averaged across endpoints."
    ),
    "fig10_strict_acceptability_heatmap": (
        "Figure 10. Number of configurations meeting strict acceptability thresholds per "
        "endpoint and method."
    ),
    "fig11_tsne_original_descriptors": (
        "Figure 11. t-SNE visualization of raw RDKit descriptor space. Exploratory "
        "visualization; not evidence of predictive performance."
    ),
    "fig12_tsne_symlog_descriptors": (
        "Figure 12. t-SNE visualization after symlog transformation. Reduces the effect of "
        "heavy tails and extreme descriptor magnitudes."
    ),
    "fig13_tsne_symlog_standardized_descriptors": (
        "Figure 13. t-SNE visualization after symlog + standardization. Most defensible "
        "preprocessing for the paper."
    ),
    "fig14_pca2d_preprocessing_comparison": (
        "Figure 14. PCA 2D projection under three preprocessing schemes for comparison."
    ),
    "fig15_explained_variance_pca_svd": (
        "Figure 15. PCA and SVD explained variance ratio sum as a function of components."
    ),
    "fig16_ae_reconstruction_vs_prediction": (
        "Figure 16. Autoencoder reconstruction loss vs downstream predictive performance. "
        "Better reconstruction does not necessarily imply better prediction."
    ),
    "fig18_method_ranking_heatmap": (
        "Figure 18. Method ranking by best RMSE increase per endpoint. Lower rank indicates "
        "better performance."
    ),
    "fig19_pareto_compression_vs_performance": (
        "Figure 19. Pareto plot showing trade-off between compression ratio and performance "
        "degradation. Point size scales with R² retained."
    ),
    "fig20_main_summary_panel": (
        "Figure 20. Main summary panel. (A) Best compressed method per endpoint. "
        "(B) RMSE increase vs components. (C) R² retained vs components. "
        "(D) Method-level average degradation."
    ),
}


def generate_reports(
    figures_generated: list[str],
    figures_skipped: list[tuple[str, str]],
) -> None:
    """
    Generate all report files.

    Parameters
    ----------
    figures_generated:
        List of figure names that were generated successfully.
    figures_skipped:
        List of (figure_name, reason) tuples for skipped figures.
    """
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")

    # --- figure_manifest.csv ---
    rows = []
    for name in figures_generated:
        rows.append({
            "figure_name": name,
            "source_file": "outputs/metrics/summary_metrics_long.csv, "
                           "outputs/metrics/tolerance_analysis.csv",
            "columns_used": "varies",
            "endpoint": "all / varies",
            "method": "all / varies",
            "script": "src/visualization/*.py",
            "generation_date": today,
            "interpretation": CAPTIONS.get(name, ""),
        })
    for name, reason in figures_skipped:
        rows.append({
            "figure_name": name,
            "source_file": "N/A",
            "columns_used": "N/A",
            "endpoint": "N/A",
            "method": "N/A",
            "script": "src/visualization/*.py",
            "generation_date": today,
            "interpretation": f"SKIPPED: {reason}",
        })
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "figure_manifest.csv", index=False)

    # --- figure_manifest.md ---
    lines = ["# Figure Manifest\n", f"Generated: {today}\n",
             "| Figure | Status | Source | Notes |",
             "|---|---|---|---|\n"]
    for name in figures_generated:
        lines.append(
            f"| {name} | OK | summary_metrics, tolerance_analysis | Generated |\n"
        )
    for name, reason in figures_skipped:
        lines.append(f"| {name} | SKIP | N/A | {reason} |\n")
    (REPORTS_DIR / "figure_manifest.md").write_text("".join(lines), encoding="utf-8")

    # --- paper_figures_report.md ---
    report_lines = [
        "# Paper Figures Report\n\n",
        f"Generated: {today}\n\n",
        "## Summary\n\n",
        f"- Figures generated: {len(figures_generated)}\n",
        f"- Figures skipped: {len(figures_skipped)}\n\n",
        "## Generated Figures\n\n",
    ]
    for name in figures_generated:
        report_lines.append(f"- `{name}`\n")
    report_lines.append("\n## Skipped Figures\n\n")
    for name, reason in figures_skipped:
        report_lines.append(f"- `{name}`: {reason}\n")
    report_lines.extend([
        "\n## Files Used\n\n",
        "- `outputs/metrics/summary_metrics_long.csv`\n",
        "- `outputs/metrics/tolerance_analysis.csv`\n",
        "- `data/raw/molecules_descriptors.csv`\n",
        "\n## Recommendations\n\n",
        "1. Original descriptors remain the strongest absolute predictor.\n",
        "2. SVD/PCA are strong linear baselines.\n",
        "3. Denoising AE competitive for excretion and toxicity.\n",
        "4. UMAP is weak as predictive representation.\n",
        "5. Practical compression range: 32–128 components.\n",
        "\n## Interpretation Warnings\n\n",
        "- Do not compare raw RMSE across endpoints directly.\n",
        "- Use RMSE increase % and R² retained % for cross-endpoint comparison.\n",
        "- t-SNE/PCA visualizations are exploratory, not predictive evidence.\n",
    ])
    (REPORTS_DIR / "paper_figures_report.md").write_text(
        "".join(report_lines), encoding="utf-8"
    )

    # --- figure_captions.md ---
    cap_lines = [
        "# Figure Captions\n\n",
        "Preliminary captions for each figure.\n\n",
    ]
    for name, caption in CAPTIONS.items():
        cap_lines.append(f"## {name}\n\n{caption}\n\n")
    (REPORTS_DIR / "figure_captions.md").write_text("".join(cap_lines), encoding="utf-8")

    print("  Reports generated.")
