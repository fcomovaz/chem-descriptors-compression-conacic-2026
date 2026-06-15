# RDKit Descriptor Compression for ADMET Prediction

## Executive Summary

This document summarizes the current experimental results for a study on **RDKit descriptor compression for ADMET endpoint prediction**.

The experimental phase is considered **complete for the conference-paper version**. The next phase is to:

- write the paper,
- generate final figures,
- build clean result tables,
- formulate hypotheses and discussion,
- document limitations and future work.

The main result is not that dimensionality reduction improves absolute predictive performance. The original RDKit descriptor baseline usually remains strongest. Instead, the study shows that several compressed representations preserve a large fraction of predictive performance while reducing dimensionality.

**Main conclusion:**

> Linear methods, especially **TruncatedSVD**, are strong and reliable baselines for compressing RDKit descriptors. **Denoising autoencoders** are competitive and win in some noisier endpoints. **UMAP** consistently underperforms as a downstream predictive representation in this setup.

---

## What This Project Investigates

The project studies the trade-off between:

- molecular descriptor dimensionality,
- predictive performance,
- runtime,
- and representation method complexity.

The central question is:

> How much predictive signal is preserved when RDKit descriptors are compressed using linear, nonlinear, and neural dimensionality reduction methods across representative ADMET endpoints?

Secondary questions:

1. Are simple linear methods such as PCA and SVD still competitive?
2. Do autoencoders provide meaningful advantages over linear compression?
3. Does UMAP preserve useful predictive information for downstream prediction?
4. Does the best compression method depend on the ADMET process?

---

## Current Status

### Completed

- Original RDKit descriptor baseline.
- PCA dimensionality reduction.
- UMAP dimensionality reduction.
- TruncatedSVD dimensionality reduction.
- Autoencoder-based dimensionality reduction:
  - MLP autoencoder.
  - Denoising autoencoder.
  - Sparse autoencoder.
  - Residual autoencoder.
  - Regularized autoencoder.
- One representative endpoint for each ADMET category.
- Repeated cross-validation experiments.
- Summary metrics collection.
- Endpoint quality utility.
- Final aggregated results table.

### Remaining Work

- Generate final plots.
- Generate final paper-ready tables.
- Write the paper.
- Refine hypotheses and discussion.
- State limitations clearly.
- Prepare conference submission.

---

## Experimental Setup

### Input Representation

The input features are precomputed RDKit molecular descriptors.

Descriptor extraction was assumed stable and complete. Therefore, the present study focuses on endpoint selection, dimensionality reduction, and downstream predictive performance.

### Downstream Model

All representations were evaluated with the same downstream model:

- **XGBoost regression**

This design isolates the effect of the representation/compression method.

### Cross-Validation

- CV splits: **4**
- CV repeats: **2**
- Total folds: **8**
- Random seed: **42**

### Metrics

The core comparable metrics are:

- RMSE
- MAE
- R²

Additional method-specific metrics were also preserved:

- PCA explained variance.
- SVD explained variance.
- UMAP fit/transform times.
- Autoencoder reconstruction loss.
- Autoencoder validation loss.
- Runtime metrics.

---

## Evaluated ADMET Endpoints

The final experiment includes one endpoint for each ADMET process:

| ADMET | Endpoint |
|---|---|
| Absorption | Absorption_Solubility_AqSolDB |
| Distribution | Distribution_BBB_Martins |
| Excretion | Excretion_Clearance_Microsome_AZ |
| Metabolism | Metabolism_CYP2D6_Veith |
| Toxicity | Toxicity_LD50_Zhu |

This gives the study complete **A-D-M-E-T** coverage:

- A: Absorption
- D: Distribution
- M: Metabolism
- E: Excretion
- T: Toxicity

---

## Evaluated Methods

The following methods were compared:

| Method | Description |
|---|---|
| Original | Full RDKit descriptor set without dimensionality reduction. |
| PCA | Linear variance-preserving compression. |
| SVD | Linear matrix factorization using TruncatedSVD. |
| UMAP | Nonlinear manifold learning. |
| MLP AE | Standard dense autoencoder. |
| Denoising AE | Autoencoder trained with input noise. |
| Sparse AE | Autoencoder with sparsity regularization. |
| Residual AE | Autoencoder with residual-style connections. |
| Regularized AE | Autoencoder with dropout/L2-style regularization. |

Evaluated component/latent dimensions:

```text
2, 4, 8, 16, 32, 64, 128
```

---

## Original Baseline Results

The original descriptor baseline usually obtains the best absolute predictive performance.

| ADMET | Endpoint | RMSE mean | RMSE std | MAE mean | MAE std | R² mean | R² std |
|---|---|---|---|---|---|---|---|
| Absorption | Absorption_Solubility_AqSolDB | 0.8617 | 0.0217 | 0.5925 | 0.0093 | 0.8630 | 0.0107 |
| Distribution | Distribution_BBB_Martins | 0.2793 | 0.0122 | 0.1597 | 0.0077 | 0.5576 | 0.0329 |
| Excretion | Excretion_Clearance_Microsome_AZ | 38.1290 | 2.2775 | 26.3271 | 1.3240 | 0.2729 | 0.0632 |
| Metabolism | Metabolism_CYP2D6_Veith | 0.3130 | 0.0039 | 0.2065 | 0.0031 | 0.3712 | 0.0136 |
| Toxicity | Toxicity_LD50_Zhu | 0.5909 | 0.0149 | 0.4344 | 0.0087 | 0.6199 | 0.0136 |

---

## Best Compressed Method per Endpoint

The table below reports the best compressed configuration for each endpoint, selected by lowest RMSE.

| ADMET | Endpoint | Best compressed method | AE type | Components | RMSE | ΔRMSE % | MAE | ΔMAE % | R² | R² retained % |
|---|---|---|---|---|---|---|---|---|---|---|
| Absorption | Absorption_Solubility_AqSolDB | svd | — | 128.0000 | 0.9334 | 8.3129 | 0.6591 | 11.2479 | 0.8394 | 97.2645 |
| Distribution | Distribution_BBB_Martins | svd | — | 64.0000 | 0.2861 | 2.4251 | 0.1724 | 7.9737 | 0.5366 | 96.2213 |
| Excretion | Excretion_Clearance_Microsome_AZ | autoencoder_denoising | denoising | 128.0000 | 39.3454 | 3.1901 | 27.6797 | 5.1379 | 0.2273 | 83.3158 |
| Metabolism | Metabolism_CYP2D6_Veith | autoencoder_mlp | mlp | 128.0000 | 0.3246 | 3.6830 | 0.2198 | 6.4208 | 0.3240 | 87.3028 |
| Toxicity | Toxicity_LD50_Zhu | autoencoder_denoising | denoising | 128.0000 | 0.6337 | 7.2336 | 0.4632 | 6.6236 | 0.5630 | 90.8265 |

---

## Top 3 Compressed Configurations per Endpoint

This table is useful for checking whether the winning method is clearly better or if multiple methods are effectively tied.

| ADMET | Endpoint | Method | AE type | Components | RMSE | ΔRMSE % | R² | R² retained % |
|---|---|---|---|---|---|---|---|---|
| Absorption | Absorption_Solubility_AqSolDB | svd | — | 128.0000 | 0.9334 | 8.3129 | 0.8394 | 97.2645 |
| Absorption | Absorption_Solubility_AqSolDB | pca | — | 128.0000 | 0.9352 | 8.5289 | 0.8388 | 97.1930 |
| Absorption | Absorption_Solubility_AqSolDB | svd | — | 64.0000 | 0.9504 | 10.2910 | 0.8335 | 96.5839 |
| Distribution | Distribution_BBB_Martins | svd | — | 64.0000 | 0.2861 | 2.4251 | 0.5366 | 96.2213 |
| Distribution | Distribution_BBB_Martins | autoencoder_denoising | denoising | 128.0000 | 0.2863 | 2.4925 | 0.5361 | 96.1348 |
| Distribution | Distribution_BBB_Martins | autoencoder_regularized | regularized | 64.0000 | 0.2864 | 2.5381 | 0.5356 | 96.0446 |
| Excretion | Excretion_Clearance_Microsome_AZ | autoencoder_denoising | denoising | 128.0000 | 39.3454 | 3.1901 | 0.2273 | 83.3158 |
| Excretion | Excretion_Clearance_Microsome_AZ | autoencoder_sparse | sparse | 128.0000 | 39.8931 | 4.6268 | 0.2055 | 75.3123 |
| Excretion | Excretion_Clearance_Microsome_AZ | autoencoder_denoising | denoising | 64.0000 | 39.9897 | 4.8800 | 0.2015 | 73.8587 |
| Metabolism | Metabolism_CYP2D6_Veith | autoencoder_mlp | mlp | 128.0000 | 0.3246 | 3.6830 | 0.3240 | 87.3028 |
| Metabolism | Metabolism_CYP2D6_Veith | autoencoder_residual | residual | 128.0000 | 0.3246 | 3.6830 | 0.3240 | 87.3028 |
| Metabolism | Metabolism_CYP2D6_Veith | autoencoder_regularized | regularized | 128.0000 | 0.3246 | 3.6830 | 0.3240 | 87.3028 |
| Toxicity | Toxicity_LD50_Zhu | autoencoder_denoising | denoising | 128.0000 | 0.6337 | 7.2336 | 0.5630 | 90.8265 |
| Toxicity | Toxicity_LD50_Zhu | pca | — | 128.0000 | 0.6374 | 7.8683 | 0.5578 | 89.9829 |
| Toxicity | Toxicity_LD50_Zhu | svd | — | 128.0000 | 0.6376 | 7.9076 | 0.5575 | 89.9248 |

---

## Method-Level Summary

For each method, the best component size per endpoint was selected first. The table below then summarizes average behavior across endpoints.

| Method | Avg ΔRMSE % | Median ΔRMSE % | Avg R² retained % | Avg best components | Avg total time | Endpoint wins |
|---|---|---|---|---|---|---|
| svd | 5.5488 | 5.1585 | 88.3099 | 96.0000 | 2.8102 | 2 |
| autoencoder_denoising | 5.6761 | 3.8618 | 90.6135 | 128.0000 | 3.4821 | 2 |
| pca | 5.6822 | 4.9825 | 88.1987 | 128.0000 | 3.4698 | 0 |
| autoencoder_regularized | 6.3468 | 5.4899 | 87.8592 | 115.2000 | 3.3181 | 0 |
| autoencoder_residual | 6.4353 | 5.4899 | 87.7042 | 115.2000 | 3.7846 | 0 |
| autoencoder_mlp | 6.4510 | 5.4899 | 87.6588 | 128.0000 | 3.5018 | 1 |
| autoencoder_sparse | 7.3833 | 4.6268 | 87.7124 | 128.0000 | 4.8765 | 0 |
| umap | 23.5856 | 15.3308 | 57.6931 | 70.4000 | 1.9622 | 0 |

---

## Main Findings

### 1. The full RDKit descriptor baseline remains the strongest absolute predictor

The original descriptor space generally achieves the best performance. This is expected because dimensionality reduction compresses information and may remove predictive signal.

This should not be interpreted as failure. The goal of the study is to quantify **controlled predictive degradation under compression**, not to prove that compression always improves prediction.

### 2. Linear methods are strong compression baselines

PCA and especially TruncatedSVD perform consistently well.

SVD wins for:

- Absorption: `Absorption_Solubility_AqSolDB`
- Distribution: `Distribution_BBB_Martins`

This suggests that a meaningful portion of useful RDKit descriptor information lies in a linearly compressible subspace.

### 3. Denoising autoencoders are competitive

Denoising autoencoders win for:

- Excretion: `Excretion_Clearance_Microsome_AZ`
- Toxicity: `Toxicity_LD50_Zhu`

This suggests that denoising objectives may help in noisier or more difficult endpoints.

### 4. UMAP underperforms for downstream prediction

UMAP does not win in any endpoint and shows the largest average degradation.

A likely interpretation is that UMAP preserves local manifold structure, but this structure is not necessarily aligned with the information required for downstream ADMET prediction using XGBoost.

UMAP may still be useful for visualization or exploratory analysis, but it is not the strongest predictive compression method in this setup.

### 5. The best latent dimension is usually high

The best compressed models often use 64 or 128 components.

This indicates that very aggressive compression, such as 2 to 16 dimensions, often removes too much predictive information.

---

## Interpretation by ADMET Process

### Absorption

Endpoint: `Absorption_Solubility_AqSolDB`

Best compressed method: **SVD with 128 components**.

Interpretation:

- Linear compression preserves most predictive signal.
- SVD and PCA are very close.
- UMAP performs substantially worse.
- Autoencoders are competitive but do not beat SVD/PCA for this endpoint.

### Distribution

Endpoint: `Distribution_BBB_Martins`

Best compressed method: **SVD with 64 components**.

Interpretation:

- This is one of the strongest compression results.
- SVD retains most of the baseline R² with only a small RMSE increase.
- Several methods are close, but SVD is the best compressed method by RMSE.

### Metabolism

Endpoint: `Metabolism_CYP2D6_Veith`

Best compressed method: **MLP autoencoder with 128 components**.

Interpretation:

- Autoencoder variants are highly competitive.
- MLP, residual, and regularized autoencoders are effectively tied at the best component size.
- PCA/SVD are also close, so the win is not a large margin.

### Excretion

Endpoint: `Excretion_Clearance_Microsome_AZ`

Best compressed method: **Denoising autoencoder with 128 components**.

Interpretation:

- This endpoint is difficult; the original R² is already low.
- Denoising AE gives the best compressed result.
- This supports the hypothesis that denoising objectives can help with noisier endpoints.

### Toxicity

Endpoint: `Toxicity_LD50_Zhu`

Best compressed method: **Denoising autoencoder with 128 components**.

Interpretation:

- Denoising AE outperforms PCA/SVD among compressed models.
- Performance degradation relative to the original baseline is moderate.
- This is a useful positive result for neural compression.

---

## Suggested Paper Framing

Avoid claiming:

> Dimensionality reduction improves ADMET prediction.

Instead, frame the paper as:

> A systematic evaluation of the compression-performance trade-off of RDKit molecular descriptors across representative ADMET endpoints.

Recommended claim:

> Compact descriptor representations can preserve substantial predictive signal with controlled performance degradation. Linear methods remain strong general-purpose baselines, while denoising autoencoders are promising for selected noisier endpoints.

---

## Suggested Hypotheses

### Hypothesis 1

RDKit descriptors contain substantial redundancy, allowing PCA and SVD to preserve much of the predictive signal at moderate latent dimensions.

### Hypothesis 2

Nonlinear manifold learning with UMAP does not necessarily preserve task-relevant information for downstream ADMET prediction.

### Hypothesis 3

Denoising autoencoders can be competitive in noisy or difficult endpoints because they learn robust latent representations.

### Hypothesis 4

The best dimensionality reduction method depends on the ADMET endpoint, but linear methods remain strong default baselines.

---

## Important Caveats

### Unified regression protocol

Some endpoints, especially BBB and CYP-related endpoints, are often treated as classification tasks in benchmark settings.

This project uses a unified regression-based downstream protocol for all endpoints in order to isolate representation compression effects.

Suggested wording:

> Although some ADMET endpoints are commonly formulated as classification tasks, this study evaluates all endpoints under a unified regression-based downstream protocol to focus on representation compression behavior.

### Original descriptors remain strongest

Compressed methods generally do not outperform the full descriptor baseline.

This is acceptable because the contribution is not absolute prediction improvement. The contribution is a systematic quantification of compression-performance trade-offs.

### Autoencoder variants require careful interpretation

Some autoencoder variants are very close or tied.

For the paper, the most important autoencoder variants are likely:

- MLP AE
- Denoising AE
- Sparse AE

Residual and regularized AEs can be reported as exploratory variants if space allows.

---

## Recommended Figures

### Figure 1 — Experimental Pipeline

Suggested flow:

```text
SMILES
  → RDKit descriptors
  → fold-wise preprocessing
  → dimensionality reduction
  → XGBoost regression
  → RMSE / MAE / R²
```

### Figure 2 — RMSE Increase vs Original Baseline

- x-axis: method
- y-axis: RMSE increase percentage
- facet or color: endpoint

Purpose:

- Compares degradation across endpoints with different target scales.

### Figure 3 — R² Retained

- x-axis: method
- y-axis: R² compressed / R² original × 100
- facet or color: endpoint

Purpose:

- Shows how much predictive signal is preserved.

### Figure 4 — Compression-Performance Trade-Off

- x-axis: number of components or compression ratio
- y-axis: RMSE or RMSE increase percentage
- color: method
- facet: endpoint

Purpose:

- Shows how performance changes as representation dimensionality increases.

### Figure 5 — Best Method per Endpoint

- bar plot of the best compressed method for each endpoint.

Purpose:

- Summarizes the main results clearly.

---

## Recommended Tables

### Table 1 — Endpoint Summary

Columns:

- ADMET process
- endpoint
- number of valid samples
- task formulation
- evaluation metrics

### Table 2 — Best Compressed Method per Endpoint

Columns:

- endpoint
- original RMSE
- original R²
- best compressed method
- best number of components
- compressed RMSE
- compressed R²
- RMSE increase percentage
- R² retained percentage

### Table 3 — Method-Level Summary

Columns:

- method
- average RMSE increase percentage
- average R² retained percentage
- number of endpoint wins
- average best number of components

---

## Suggested Abstract Draft

This study evaluates the compression-performance trade-off of RDKit molecular descriptors across representative ADMET endpoints. We compare original descriptors against PCA, TruncatedSVD, UMAP, and several autoencoder variants under a leakage-free repeated cross-validation protocol using XGBoost as a common downstream regressor. Results show that the full descriptor space generally achieves the strongest predictive performance, but compressed representations can preserve a substantial fraction of the predictive signal. TruncatedSVD and PCA are strong linear baselines, particularly for absorption and distribution endpoints, while denoising autoencoders are competitive in excretion and toxicity endpoints. UMAP shows the largest degradation, suggesting that manifold-preserving embeddings may not be optimal for downstream descriptor-based ADMET prediction. Overall, the findings indicate that compact descriptor representations can provide useful compression with controlled performance loss.

---

## Final Project Conclusion

The experimental part of the project is complete for the conference-paper version.

The next phase is paper preparation:

1. Generate final figures.
2. Generate clean result tables.
3. Write methodology.
4. Write results.
5. Discuss hypotheses and limitations.
6. Prepare the conference submission.

No additional large-scale experiments are required for the current conference paper unless collaborators or reviewers request them.

Future extended work may include:

- Classification-specific evaluation for BBB and CYP endpoints.
- Hyperparameter optimization for UMAP and autoencoders.
- Scaffold split validation.
- Spearman correlation for pharmacokinetic endpoints.
- SHAP or feature importance analysis.
- Supervised dimensionality reduction methods.

---

## Practical Files to Review

Collaborators should review:

```text
outputs/metrics/summary_metrics_long.csv
outputs/metrics/endpoint_quality.csv
outputs/runs/<run_id>/summary_metrics.json
outputs/runs/<run_id>/fold_metrics.csv
```

Core scripts:

```text
src/dimensionality_reduction/original_run.py
src/dimensionality_reduction/pca_run.py
src/dimensionality_reduction/svd_run.py
src/dimensionality_reduction/umap_run.py
src/dimensionality_reduction/autoencoder_run.py
src/utils/collect_summary_metrics.py
src/utils/endpoint_quality.py
```


