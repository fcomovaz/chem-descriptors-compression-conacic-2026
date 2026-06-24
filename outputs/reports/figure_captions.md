# Figure Captions

Preliminary captions for each figure.

## fig01_experimental_pipeline

Figure 1. Experimental pipeline. SMILES strings are converted to RDKit molecular descriptors, preprocessed fold-wise, transformed using dimensionality reduction methods, and evaluated with XGBoost regression.

## fig02_original_baseline_by_endpoint

Figure 2. Original RDKit descriptor baseline performance across ADMET endpoints. Error bars represent standard deviation across cross-validation folds. RMSE cannot be compared directly across endpoints due to different scales.

## fig03_best_compressed_per_endpoint

Figure 3. Best compressed representation per endpoint selected by lowest RMSE. (A) RMSE increase relative to original baseline. (B) R² retained relative to original baseline.

## fig04_top3_compressed_configs

Figure 4. Top 3 compressed configurations per endpoint ranked by RMSE increase percentage.

## fig05_rmse_increase_vs_components

Figure 5. Compression–performance trade-off. RMSE increase relative to the original baseline is shown as a function of latent dimensionality. Linear methods preserve performance more reliably than UMAP.

## fig06_r2_retained_vs_components

Figure 6. Predictive signal retained after descriptor compression. R² retained is the ratio of compressed-model R² to original-baseline R².

## fig07_mae_increase_vs_components

Figure 7. MAE increase relative to the original baseline as a function of latent dimensionality.

## fig08_method_level_summary

Figure 8. Method-level summary across endpoints. SVD/PCA are strong baselines; UMAP performs worst.

## fig09_runtime_by_method

Figure 9. Runtime comparison across descriptor compression methods using best configuration per endpoint.

## fig09b_runtime_vs_components

Figure 9b. Runtime vs number of components averaged across endpoints.

## fig10_strict_acceptability_heatmap

Figure 10. Number of configurations meeting strict acceptability thresholds per endpoint and method.

## fig11_tsne_original_descriptors

Figure 11. t-SNE visualization of raw RDKit descriptor space. Exploratory visualization; not evidence of predictive performance.

## fig12_tsne_symlog_descriptors

Figure 12. t-SNE visualization after symlog transformation. Reduces the effect of heavy tails and extreme descriptor magnitudes.

## fig13_tsne_symlog_standardized_descriptors

Figure 13. t-SNE visualization after symlog + standardization. Most defensible preprocessing for the paper.

## fig14_pca2d_preprocessing_comparison

Figure 14. PCA 2D projection under three preprocessing schemes for comparison.

## fig15_explained_variance_pca_svd

Figure 15. PCA and SVD explained variance ratio sum as a function of components.

## fig16_ae_reconstruction_vs_prediction

Figure 16. Autoencoder reconstruction loss vs downstream predictive performance. Better reconstruction does not necessarily imply better prediction.

## fig18_method_ranking_heatmap

Figure 18. Method ranking by best RMSE increase per endpoint. Lower rank indicates better performance.

## fig19_pareto_compression_vs_performance

Figure 19. Pareto plot showing trade-off between compression ratio and performance degradation. Point size scales with R² retained.

## fig20_main_summary_panel

Figure 20. Main summary panel. (A) Best compressed method per endpoint. (B) RMSE increase vs components. (C) R² retained vs components. (D) Method-level average degradation.

