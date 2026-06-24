# Paper Figures Report

Generated: 2026-06-24

## Summary

- Figures generated: 17
- Figures skipped: 4

## Generated Figures

- `fig01_experimental_pipeline`
- `fig02_original_baseline_by_endpoint`
- `fig03_best_compressed_per_endpoint`
- `fig04_top3_compressed_configs`
- `fig05_rmse_increase_vs_components`
- `fig06_r2_retained_vs_components`
- `fig07_mae_increase_vs_components`
- `fig08_method_level_summary`
- `fig09_runtime_by_method`
- `fig09b_runtime_vs_components`
- `fig10_strict_acceptability_heatmap`
- `fig14_pca2d_preprocessing_comparison`
- `fig15_explained_variance_pca_svd`
- `fig16_ae_reconstruction_vs_prediction`
- `fig18_method_ranking_heatmap`
- `fig19_pareto_compression_vs_performance`
- `fig20_main_summary_panel`

## Skipped Figures

- `fig11_tsne_original_descriptors`: TSNE.__init__() got an unexpected keyword argument 'n_iter'
- `fig12_tsne_symlog_descriptors`: TSNE.__init__() got an unexpected keyword argument 'n_iter'
- `fig13_tsne_symlog_standardized_descriptors`: TSNE.__init__() got an unexpected keyword argument 'n_iter'
- `fig17_predictions`: No predictions.csv files available

## Files Used

- `outputs/metrics/summary_metrics_long.csv`
- `outputs/metrics/tolerance_analysis.csv`
- `data/raw/molecules_descriptors.csv`

## Recommendations

1. Original descriptors remain the strongest absolute predictor.
2. SVD/PCA are strong linear baselines.
3. Denoising AE competitive for excretion and toxicity.
4. UMAP is weak as predictive representation.
5. Practical compression range: 32–128 components.

## Interpretation Warnings

- Do not compare raw RMSE across endpoints directly.
- Use RMSE increase % and R² retained % for cross-endpoint comparison.
- t-SNE/PCA visualizations are exploratory, not predictive evidence.
