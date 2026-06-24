# RDKit Descriptor Compression for ADMET Regression

## Executive Summary

This document summarizes the corrected experimental results for a study on **RDKit descriptor compression for ADMET endpoint prediction**.

The current version uses only **regression endpoints** from `results2.txt`. The corrected endpoint set includes four ADMET processes:

- **Absorption**
- **Distribution**
- **Excretion**
- **Toxicity**

The experimental phase is considered **complete for the conference-paper version**. The next phase is to:

- write the paper,
- generate final figures,
- build clean result tables,
- formulate hypotheses and discussion,
- document limitations and future work.

The main result is not that dimensionality reduction improves absolute predictive performance. The original RDKit descriptor baseline usually remains strongest. Instead, the study shows that several compressed representations preserve a large fraction of predictive performance while reducing descriptor dimensionality.

**Main conclusion:**

> Linear methods, especially **TruncatedSVD**, are strong and reliable baselines for compressing RDKit descriptors. **Denoising autoencoders** are competitive and win in selected noisier endpoints. **UMAP** consistently underperforms as a downstream predictive representation in this setup.

---

## What This Project Investigates

The project studies the trade-off between:

- molecular descriptor dimensionality,
- predictive performance,
- runtime,
- and representation method complexity.

The central question is:

> How much predictive signal is preserved when RDKit descriptors are compressed using linear, nonlinear, and neural dimensionality reduction methods across representative ADMET regression endpoints?

Secondary questions:

1. Are simple linear methods such as PCA and SVD still competitive?
2. Do autoencoders provide meaningful advantages over linear compression?
3. Does UMAP preserve useful predictive information for downstream regression?
4. Does the best compression method depend on the ADMET process?
5. What compression range offers a practical balance between lower dimensionality and controlled performance degradation?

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
- Corrected regression-only endpoint set.
- Repeated cross-validation experiments.
- Summary metrics collection.
- Endpoint quality utility.
- Final aggregated results table.
- Updated README aligned with `results2.txt`.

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

The input features are precomputed **RDKit molecular descriptors**.

Descriptor extraction was assumed stable and complete. Therefore, the present study focuses on endpoint selection, dimensionality reduction, and downstream predictive performance.

### Downstream Model

All representations were evaluated with the same downstream model:

- **XGBoost regression**

This design isolates the effect of the representation/compression method. Since the downstream model is fixed, performance differences are interpreted primarily as differences in how much task-relevant signal each representation preserves.

### Cross-Validation

- CV splits: **4**
- CV repeats: **2**
- Total folds: **8**
- Random seed: **42**

### Autoencoder Training Setup

- Epochs: **50**
- Batch size: **256**
- Early stopping patience: **5**
- Learning rate: **0.001**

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
- RMSE increase relative to the original baseline.
- R² retained relative to the original baseline.

---

## Evaluated ADMET Endpoints

The corrected experiment includes the following regression endpoints:

| ADMET | Endpoint |
|---|---|
| Absorption | Absorption_Solubility_AqSolDB |
| Distribution | Distribution_PPBR_AZ |
| Excretion | Excretion_Clearance_Microsome_AZ |
| Toxicity | Toxicity_LD50_Zhu |

This corrected version should be described as **A-D-E-T coverage**, not full A-D-M-E-T coverage, because the corrected result file does not include a metabolism endpoint.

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

The original descriptor baseline obtains the best absolute predictive performance for the corrected endpoints.

| ADMET        | Endpoint                         |   RMSE mean |   RMSE std |   MAE mean |   MAE std |   R² mean |   R² std |
|:-------------|:---------------------------------|------------:|-----------:|-----------:|----------:|----------:|---------:|
| Absorption   | Absorption_Solubility_AqSolDB    |      0.8617 |     0.0217 |     0.5925 |    0.0093 |    0.863  |   0.0107 |
| Distribution | Distribution_PPBR_AZ             |     12.4462 |     0.6366 |     7.8925 |    0.2443 |    0.4395 |   0.0403 |
| Excretion    | Excretion_Clearance_Microsome_AZ |     38.129  |     2.2775 |    26.3271 |    1.324  |    0.2729 |   0.0632 |
| Toxicity     | Toxicity_LD50_Zhu                |      0.5909 |     0.0149 |     0.4344 |    0.0087 |    0.6199 |   0.0136 |

---

## Best Compressed Method per Endpoint

The table below reports the best compressed configuration for each endpoint, selected by lowest RMSE.

| ADMET        | Endpoint                         | Best compressed method   | AE type   |   Components |    RMSE |   ΔRMSE % |     MAE |   ΔMAE % |     R² |   R² retained % |
|:-------------|:---------------------------------|:-------------------------|:----------|-------------:|--------:|----------:|--------:|---------:|-------:|----------------:|
| Absorption   | Absorption_Solubility_AqSolDB    | svd                      | —         |          128 |  0.9334 |    8.3129 |  0.6591 |  11.2479 | 0.8394 |         97.2645 |
| Distribution | Distribution_PPBR_AZ             | svd                      | —         |           32 | 13.0214 |    4.6216 |  8.3057 |   5.2355 | 0.3871 |         88.0888 |
| Excretion    | Excretion_Clearance_Microsome_AZ | autoencoder_denoising    | denoising |          128 | 39.3454 |    3.1901 | 27.6797 |   5.1379 | 0.2273 |         83.3158 |
| Toxicity     | Toxicity_LD50_Zhu                | autoencoder_denoising    | denoising |          128 |  0.6337 |    7.2336 |  0.4632 |   6.6236 | 0.563  |         90.8265 |

Quick summary:

- **Absorption** (`Absorption_Solubility_AqSolDB`): `svd`, k=128, RMSE=0.9334, R² retained=97.2645%.
- **Distribution** (`Distribution_PPBR_AZ`): `svd`, k=32, RMSE=13.0214, R² retained=88.0888%.
- **Excretion** (`Excretion_Clearance_Microsome_AZ`): `autoencoder_denoising`, k=128, RMSE=39.3454, R² retained=83.3158%.
- **Toxicity** (`Toxicity_LD50_Zhu`): `autoencoder_denoising`, k=128, RMSE=0.6337, R² retained=90.8265%.

---

## Top 3 Compressed Configurations per Endpoint

This table is useful for checking whether the winning method is clearly better or if multiple methods are effectively tied.

| ADMET        | Endpoint                         | Method                | AE type   |   Components |    RMSE |   ΔRMSE % |     R² |   R² retained % |
|:-------------|:---------------------------------|:----------------------|:----------|-------------:|--------:|----------:|-------:|----------------:|
| Absorption   | Absorption_Solubility_AqSolDB    | svd                   | —         |          128 |  0.9334 |    8.3129 | 0.8394 |         97.2645 |
| Absorption   | Absorption_Solubility_AqSolDB    | pca                   | —         |          128 |  0.9352 |    8.5289 | 0.8388 |         97.193  |
| Absorption   | Absorption_Solubility_AqSolDB    | svd                   | —         |           64 |  0.9504 |   10.291  | 0.8335 |         96.5839 |
| Distribution | Distribution_PPBR_AZ             | svd                   | —         |           32 | 13.0214 |    4.6216 | 0.3871 |         88.0888 |
| Distribution | Distribution_PPBR_AZ             | autoencoder_denoising | denoising |          128 | 13.0666 |    4.9846 | 0.383  |         87.1427 |
| Distribution | Distribution_PPBR_AZ             | pca                   | —         |           64 | 13.0846 |    5.1289 | 0.3813 |         86.7602 |
| Excretion    | Excretion_Clearance_Microsome_AZ | autoencoder_denoising | denoising |          128 | 39.3454 |    3.1901 | 0.2273 |         83.3158 |
| Excretion    | Excretion_Clearance_Microsome_AZ | autoencoder_sparse    | sparse    |          128 | 39.8931 |    4.6268 | 0.2055 |         75.3123 |
| Excretion    | Excretion_Clearance_Microsome_AZ | autoencoder_denoising | denoising |           64 | 39.9897 |    4.88   | 0.2015 |         73.8587 |
| Toxicity     | Toxicity_LD50_Zhu                | autoencoder_denoising | denoising |          128 |  0.6337 |    7.2336 | 0.563  |         90.8265 |
| Toxicity     | Toxicity_LD50_Zhu                | pca                   | —         |          128 |  0.6374 |    7.8683 | 0.5578 |         89.9829 |
| Toxicity     | Toxicity_LD50_Zhu                | svd                   | —         |          128 |  0.6376 |    7.9076 | 0.5575 |         89.9248 |

---

## Method-Level Summary

For each method, the best component size per endpoint was selected first. The table below then summarizes average behavior across the corrected endpoints.

| Method                  |   Avg ΔRMSE % |   Median ΔRMSE % |   Avg R² retained % |   Avg best components |   Avg total time |   Endpoint wins |
|:------------------------|--------------:|-----------------:|--------------------:|----------------------:|-----------------:|----------------:|
| svd                     |        6.5002 |           6.5331 |             86.7553 |                    80 |           2.4988 |               2 |
| autoencoder_denoising   |        6.7527 |           6.1091 |             89.35   |                   128 |           3.7153 |               2 |
| pca                     |        6.6272 |           6.4986 |             86.4811 |                   112 |           3.2018 |               0 |
| autoencoder_mlp         |        7.7386 |           6.7666 |             85.4827 |                   128 |           3.7465 |               0 |
| autoencoder_residual    |        7.7386 |           6.7666 |             85.4827 |                   128 |           3.7516 |               0 |
| autoencoder_regularized |        7.7386 |           6.7666 |             85.4827 |                   128 |           3.9205 |               0 |
| autoencoder_sparse      |        8.7221 |           7.3611 |             85.7567 |                   128 |           5.3715 |               0 |
| umap                    |       29.1369 |          23.9193 |             46.4792 |                    56 |           1.9009 |               0 |

---

## Main Findings

### 1. The full RDKit descriptor baseline remains the strongest absolute predictor

The original descriptor space generally achieves the best performance. This is expected because dimensionality reduction compresses information and may remove predictive signal.

This should not be interpreted as failure. The goal of the study is to quantify **controlled predictive degradation under compression**, not to prove that compression always improves prediction.

### 2. Linear methods are strong compression baselines

PCA and especially TruncatedSVD perform consistently well.

SVD wins for:

- Absorption: `Absorption_Solubility_AqSolDB`
- Distribution: `Distribution_PPBR_AZ`

This suggests that a meaningful portion of useful RDKit descriptor information lies in a linearly compressible subspace.

### 3. Denoising autoencoders are competitive

Denoising autoencoders win for:

- Excretion: `Excretion_Clearance_Microsome_AZ`
- Toxicity: `Toxicity_LD50_Zhu`

This supports the hypothesis that denoising objectives may help in noisier or more difficult endpoints.

### 4. UMAP underperforms for downstream prediction

UMAP does not win in any corrected endpoint and shows the largest average degradation.

A likely interpretation is that UMAP preserves local manifold structure, but this structure is not necessarily aligned with the information required for downstream ADMET regression using XGBoost.

UMAP may still be useful for visualization or exploratory analysis, but it is not the strongest predictive compression method in this setup.

### 5. The best latent dimension is usually moderate to high

The best compressed models often use **32, 64, or 128 components**.

This indicates that very aggressive compression, such as 2 to 16 dimensions, often removes too much predictive information.

---

## Interpretation by ADMET Process

### Absorption

Endpoint: `Absorption_Solubility_AqSolDB`

- Best compressed method: **TruncatedSVD with 128 components**.
- Linear compression preserves most of the predictive signal.
- SVD and PCA are nearly tied, which supports the idea that much of the relevant descriptor signal is linearly compressible.
- Autoencoders are competitive, especially at 128 components, but they do not outperform SVD/PCA for this endpoint.
- UMAP performs substantially worse as a downstream predictive representation.

### Distribution

Endpoint: `Distribution_PPBR_AZ`

- Best compressed method: **TruncatedSVD with 32 components**.
- This is the strongest moderate-compression result in the corrected endpoint set.
- SVD achieves the best RMSE while using far fewer components than the 128-component configurations.
- PCA and several autoencoders remain close, suggesting multiple representations preserve useful signal.
- UMAP again underperforms relative to the strongest alternatives.

### Excretion

Endpoint: `Excretion_Clearance_Microsome_AZ`

- Best compressed method: **Denoising autoencoder with 128 components**.
- This endpoint is difficult because the original baseline R² is already low.
- The denoising AE gives the lowest compressed RMSE.
- This supports the hypothesis that denoising objectives can help when the endpoint is noisy or weakly represented by the descriptors.
- PCA/SVD are still competitive but do not beat the denoising AE by RMSE.

### Toxicity

Endpoint: `Toxicity_LD50_Zhu`

- Best compressed method: **Denoising autoencoder with 128 components**.
- The degradation relative to the original baseline is moderate.
- PCA and SVD are close to the denoising AE, so the neural advantage should be interpreted carefully.
- This remains a useful positive result for neural compression because the best autoencoder preserves over 90% of the baseline R².
- UMAP does not provide a competitive predictive embedding.


---

## Strict Acceptability Summary

A strict rule was used to determine whether a compressed representation remained close enough to the original baseline.

| Method                  |   Strict OK configs |   Not strict configs |
|:------------------------|--------------------:|---------------------:|
| original                |                   4 |                    0 |
| pca                     |                  11 |                   17 |
| svd                     |                  11 |                   17 |
| umap                    |                   0 |                   28 |
| autoencoder_mlp         |                   7 |                   21 |
| autoencoder_denoising   |                   6 |                   22 |
| autoencoder_sparse      |                   5 |                   23 |
| autoencoder_residual    |                   7 |                   21 |
| autoencoder_regularized |                   5 |                   23 |

Important interpretation:

- **UMAP has zero strict-acceptable configurations** in the corrected file.
- **PCA and SVD** produce the strongest classical compression baselines.
- **Autoencoders** become more competitive at larger latent dimensions, especially the denoising autoencoder.

---

## Suggested Paper Framing

Avoid claiming:

> Dimensionality reduction improves ADMET prediction.

Instead, frame the paper as:

> A systematic evaluation of the compression-performance trade-off of RDKit molecular descriptors across representative ADMET regression endpoints.

Recommended claim:

> Compact descriptor representations can preserve substantial predictive signal with controlled performance degradation. Linear methods remain strong general-purpose baselines, while denoising autoencoders are promising for selected noisier endpoints.

---

## Suggested Hypotheses

### Hypothesis 1

RDKit descriptors contain substantial redundancy, allowing PCA and SVD to preserve much of the predictive signal at moderate latent dimensions.

### Hypothesis 2

Nonlinear manifold learning with UMAP does not necessarily preserve task-relevant information for downstream ADMET regression.

### Hypothesis 3

Denoising autoencoders can be competitive in noisy or difficult endpoints because they learn robust latent representations.

### Hypothesis 4

The best dimensionality reduction method depends on the ADMET endpoint, but linear methods remain strong default baselines.

---

## Important Caveats

### Unified regression protocol

This project uses a unified regression-based downstream protocol for all corrected endpoints in order to isolate representation compression effects.

Suggested wording:

> This study evaluates all corrected endpoints under a unified regression-based downstream protocol to focus on representation compression behavior.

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

### Corrected endpoint scope

The corrected result file contains four endpoints. The paper should not describe this corrected version as full A-D-M-E-T coverage unless a metabolism endpoint is added back later.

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

### Table 4 — Top 3 Configurations per Endpoint

Columns:

- endpoint
- method
- autoencoder type, if applicable
- number of components
- RMSE
- MAE
- R²
- RMSE increase percentage
- R² retained percentage

---

## Suggested Abstract Draft

This study evaluates the compression-performance trade-off of RDKit molecular descriptors across representative ADMET regression endpoints. We compare original descriptors against PCA, TruncatedSVD, UMAP, and several autoencoder variants under a repeated cross-validation protocol using XGBoost as a common downstream regressor. Results show that the full descriptor space generally achieves the strongest predictive performance, but compressed representations can preserve a substantial fraction of the predictive signal. TruncatedSVD and PCA are strong linear baselines, particularly for absorption and distribution endpoints, while denoising autoencoders are competitive in excretion and toxicity endpoints. UMAP shows the largest degradation, suggesting that manifold-preserving embeddings may not be optimal for downstream descriptor-based ADMET regression. Overall, the findings indicate that compact descriptor representations can provide useful compression with controlled performance loss.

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

No additional large-scale experiments are required for the current conference paper unless reviewers request them.

Future extended work may include:

- Adding a metabolism endpoint to recover full A-D-M-E-T coverage.
- Hyperparameter optimization for UMAP and autoencoders.
- Scaffold split validation.
- Spearman correlation for pharmacokinetic endpoints.
- SHAP or feature importance analysis.
- Supervised dimensionality reduction methods.
- Task-specific evaluation protocols if future endpoints require different formulations.

---

## Practical Files to Review

Primary metric files:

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

Recommended output folders:

```text
outputs/runs/
outputs/metrics/
outputs/figures/
outputs/reports/
outputs/representations/
outputs/models/
outputs/logs/
```

---

## Repository Structure

Suggested structure:

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── outputs/
│   ├── runs/
│   ├── metrics/
│   ├── figures/
│   ├── logs/
│   ├── reports/
│   ├── representations/
│   └── models/
├── src/
│   ├── config/
│   ├── data/
│   ├── dimensionality_reduction/
│   ├── modeling/
│   ├── utils/
│   └── visualization/
├── tests/
│   └── smoke/
├── results2.txt
└── README.md
```
