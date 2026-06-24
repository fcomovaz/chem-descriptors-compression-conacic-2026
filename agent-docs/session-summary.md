# Session Summary

## Project Summary for AI Agent: RDKit Descriptor Compression for ADMET Regression

## One-line summary

This project evaluates how much predictive signal is preserved when RDKit molecular descriptors are compressed using PCA, TruncatedSVD, UMAP, and autoencoder variants before training XGBoost regression models on ADMET endpoints.

---

## Scientific objective

The project studies the **compression–performance trade-off** of descriptor-based molecular representations.

The goal is **not** to prove that compression improves predictive accuracy over the full descriptor baseline. Instead, the goal is to quantify how much performance is lost, or retained, when reducing descriptor dimensionality.

Central research question:

> How much predictive signal is preserved when RDKit descriptors are compressed using linear, nonlinear, and neural dimensionality reduction methods across representative ADMET regression endpoints?

---

## Corrected endpoint scope

The corrected experiment contains exactly four regression endpoints:

| ADMET category | Endpoint |
|---|---|
| Absorption | `Absorption_Solubility_AqSolDB` |
| Distribution | `Distribution_PPBR_AZ` |
| Excretion | `Excretion_Clearance_Microsome_AZ` |
| Toxicity | `Toxicity_LD50_Zhu` |

Important:

- This is **A-D-E-T coverage**, not full A-D-M-E-T coverage.
- Do not include metabolism unless a corrected metabolism endpoint is later added.
- Do not include removed endpoints.

Removed/invalid for current corrected version:

```text
Distribution_BBB_Martins
Metabolism_CYP2D6_Veith
Absorption_Lipophilicity_AstraZeneca
```

---

## Methods evaluated

The project compares one uncompressed baseline and several compressed representations.

### Baseline

- `original`: full RDKit descriptor set without dimensionality reduction.

### Classical compression methods

- `pca`: Principal Component Analysis.
- `svd`: TruncatedSVD.
- `umap`: Uniform Manifold Approximation and Projection.

### Autoencoder compression methods

- `autoencoder_mlp`
- `autoencoder_denoising`
- `autoencoder_sparse`
- `autoencoder_residual`
- `autoencoder_regularized`

### Component grid

```text
2, 4, 8, 16, 32, 64, 128
```

---

## Experimental setup

### Input representation

- Input molecules are represented as RDKit molecular descriptors.
- SMILES strings are used as molecular identifiers.
- Descriptor extraction is considered fixed and stable.

### Downstream model

All representations are evaluated with the same downstream model:

```text
XGBoost regression
```

This isolates the effect of representation/compression method.

### Cross-validation

```text
CV splits: 4
CV repeats: 2
Total folds: 8
Random seed: 42
```

### Autoencoder training

```text
Epochs: 50
Batch size: 256
Early stopping patience: 5
Learning rate: 0.001
```

---

## Core metrics

The main comparable metrics are:

- RMSE
- MAE
- R²

Derived metrics:

- RMSE delta
- RMSE increase percentage
- MAE delta
- MAE increase percentage
- R² delta
- R² retained percentage
- strict acceptability flags

Method-specific metrics:

- PCA explained variance ratio sum
- SVD explained variance ratio sum
- UMAP fit/transform time
- Autoencoder reconstruction loss
- Autoencoder validation loss
- Runtime metrics

---

## Main result interpretation

### Main conclusion

The original RDKit descriptor baseline is usually the strongest absolute predictor, but compressed representations can preserve substantial predictive signal.

### Method-level findings

1. **TruncatedSVD and PCA are strong linear baselines.**
   - SVD wins for absorption and distribution.

2. **Denoising autoencoders are competitive in harder/noisier endpoints.**
   - Denoising AE wins for excretion and toxicity.

3. **UMAP underperforms as a predictive representation.**
   - UMAP may still be useful for visualization, but not as the best downstream regression embedding.

4. **Best latent dimensions are usually moderate to high.**
   - Strong results typically occur at 32, 64, or 128 components.
   - Very aggressive compression to 2–16 components often removes too much predictive signal.

---

## Best compressed results from corrected experiment

| ADMET | Endpoint | Best compressed method | Components | RMSE | RMSE increase % | MAE | R² | R² retained % |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Absorption | `Absorption_Solubility_AqSolDB` | `svd` | 128 | 0.9334 | 8.3129 | 0.6591 | 0.8394 | 97.2645 |
| Distribution | `Distribution_PPBR_AZ` | `svd` | 32 | 13.0214 | 4.6216 | 8.3057 | 0.3871 | 88.0888 |
| Excretion | `Excretion_Clearance_Microsome_AZ` | `autoencoder_denoising` | 128 | 39.3454 | 3.1901 | 27.6797 | 0.2273 | 83.3158 |
| Toxicity | `Toxicity_LD50_Zhu` | `autoencoder_denoising` | 128 | 0.6337 | 7.2336 | 0.4632 | 0.5630 | 90.8265 |

---

## Original baseline results

| ADMET | Endpoint | RMSE mean | RMSE std | MAE mean | MAE std | R² mean | R² std |
|---|---|---:|---:|---:|---:|---:|---:|
| Absorption | `Absorption_Solubility_AqSolDB` | 0.8617 | 0.0217 | 0.5925 | 0.0093 | 0.8630 | 0.0107 |
| Distribution | `Distribution_PPBR_AZ` | 12.4462 | 0.6366 | 7.8925 | 0.2443 | 0.4395 | 0.0403 |
| Excretion | `Excretion_Clearance_Microsome_AZ` | 38.1290 | 2.2775 | 26.3271 | 1.3240 | 0.2729 | 0.0632 |
| Toxicity | `Toxicity_LD50_Zhu` | 0.5909 | 0.0149 | 0.4344 | 0.0087 | 0.6199 | 0.0136 |

---

## Files and folders likely present

Important files:

```text
results2.txt
outputs/metrics/summary_metrics_long.csv
outputs/metrics/endpoint_quality.csv
outputs/runs/<run_id>/summary_metrics.json
outputs/runs/<run_id>/fold_metrics.csv
outputs/runs/<run_id>/predictions.csv
```

Important scripts:

```text
src/dimensionality_reduction/original_run.py
src/dimensionality_reduction/pca_run.py
src/dimensionality_reduction/svd_run.py
src/dimensionality_reduction/umap_run.py
src/dimensionality_reduction/autoencoder_run.py
src/utils/collect_summary_metrics.py
src/utils/endpoint_quality.py
```

Recommended output folders:

```text
outputs/figures/
outputs/figures/paper/
outputs/reports/
outputs/metrics/
outputs/representations/
outputs/models/
outputs/logs/
```

---

## Figures that are important for the paper

The agent should generate scientific-level figures, especially:

1. Experimental pipeline diagram.
2. Original baseline performance by endpoint.
3. Best compressed method per endpoint.
4. Top 3 compressed configurations per endpoint.
5. RMSE increase vs number of components.
6. R² retained vs number of components.
7. MAE increase vs number of components.
8. Method-level summary.
9. Runtime comparison.
10. Strict acceptability heatmap.
11. t-SNE of original descriptors.
12. t-SNE after symlog preprocessing.
13. t-SNE after symlog + standardization.
14. PCA 2D preprocessing comparison.
15. PCA/SVD explained variance.
16. Autoencoder reconstruction loss vs predictive performance.
17. Prediction and residual plots if predictions are available.
18. Method ranking heatmap.
19. Pareto plot: compression vs performance.
20. Final multi-panel summary figure.

---

## Key paper claims to support visually

1. Original descriptors are strongest in absolute performance.
2. SVD/PCA preserve much of the predictive signal.
3. Denoising AE is competitive for excretion and toxicity.
4. UMAP is weak as a downstream predictive representation.
5. Useful compression usually requires 32–128 components.
6. Runtime and complexity differ across methods.
7. Autoencoder reconstruction quality may not perfectly correlate with downstream predictive quality.

---

## Important caveats

- t-SNE and PCA visualizations are exploratory.
- Do not use t-SNE plots as primary evidence of predictive superiority.
- Do not compare raw RMSE across endpoints with different units/scales as if they were directly equivalent.
- Use RMSE increase percentage and R² retained percentage for cross-endpoint comparison.
- Do not claim full A-D-M-E-T coverage unless metabolism is added.
- Do not claim compression improves prediction; claim it preserves signal with controlled degradation.

---

## Suggested paper framing

Recommended claim:

> Compact RDKit descriptor representations can preserve substantial predictive signal with controlled degradation. Linear methods remain strong general-purpose baselines, while denoising autoencoders are promising for selected harder endpoints.

Avoid claiming:

> Dimensionality reduction improves ADMET prediction.

---

## Suggested title

Recommended title:

> Benchmarking RDKit Descriptor Compression for Regression-Based ADMET Prediction

Alternative:

> Compression–Performance Trade-Offs in RDKit Descriptor-Based ADMET Regression