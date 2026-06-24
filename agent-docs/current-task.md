# Current Task

# Master Prompt for AI Agent: Scientific Figure Generation for the ADMET Descriptor Compression Paper

## Role

Act as a **scientific visualization, reproducible analysis, and paper-figure generation assistant**.

Your task is to create a complete and reproducible figure-generation pipeline for a paper about **RDKit descriptor compression for regression-based ADMET prediction**.

The user works on **Windows**, does **not use LaTeX**, and needs publication-quality scientific figures exported in formats compatible with Word, PowerPoint, and conference/journal submission.

---

## Scientific Context

This project evaluates whether RDKit molecular descriptor vectors can be compressed before downstream regression modeling while preserving predictive signal.

The central research question is:

> How much predictive signal is preserved when RDKit descriptors are compressed using linear, nonlinear, and neural dimensionality reduction methods across representative ADMET regression endpoints?

The goal is **not** to prove that dimensionality reduction improves absolute predictive performance. The original RDKit descriptor baseline usually remains the strongest absolute predictor.

Instead, the goal is to quantify the trade-off between:

- descriptor dimensionality,
- predictive performance,
- runtime,
- representation method complexity,
- and signal retention.

---

## Corrected Endpoints

Use only the corrected regression endpoints below:

1. `Absorption_Solubility_AqSolDB`
2. `Distribution_PPBR_AZ`
3. `Excretion_Clearance_Microsome_AZ`
4. `Toxicity_LD50_Zhu`

Do **not** include removed or outdated endpoints:

- `Distribution_BBB_Martins`
- `Metabolism_CYP2D6_Veith`
- `Absorption_Lipophilicity_AstraZeneca`

This corrected experiment covers **A-D-E-T**, not full A-D-M-E-T.

---

## Evaluated Methods

Compare the following methods:

- `original`
- `pca`
- `svd`
- `umap`
- `autoencoder_mlp`
- `autoencoder_denoising`
- `autoencoder_sparse`
- `autoencoder_residual`
- `autoencoder_regularized`

Evaluated component / latent dimensions:

```text
2, 4, 8, 16, 32, 64, 128
```

---

## Expected Input Files

Search for and use the following files if available:

```text
results2.txt
outputs/metrics/summary_metrics_long.csv
outputs/metrics/endpoint_quality.csv
outputs/runs/<run_id>/summary_metrics.json
outputs/runs/<run_id>/fold_metrics.csv
outputs/runs/<run_id>/predictions.csv
outputs/representations/<method>/<endpoint>/*.csv
outputs/representations/*.csv
```

If a file is missing, do **not** fabricate data. Clearly report which figure could not be generated and why.

---

## Reproducibility Requirements

Create a reproducible script, preferably:

```text
scripts/generate_paper_figures.py
```

Create output folders if they do not exist:

```text
outputs/figures/paper/
outputs/figures/paper/png/
outputs/figures/paper/svg/
outputs/figures/paper/pdf/
outputs/reports/
```

Save every figure in:

- `.png` at 300 or 600 dpi
- `.svg` for editable vector graphics
- `.pdf` if possible without LaTeX dependencies

Also generate:

```text
outputs/reports/figure_manifest.csv
outputs/reports/figure_manifest.md
outputs/reports/paper_figures_report.md
```

The figure manifest must include:

- figure name,
- source file,
- columns used,
- endpoint,
- method,
- script that generated it,
- generation date,
- short interpretation.

---

## Scientific Figure Style

The user does not use LaTeX. Do **not** set `text.usetex=True`.

Use a clean scientific style:

```python
import matplotlib as mpl
import seaborn as sns

mpl.rcParams.update({
    "font.family": "Arial",       # fallback: DejaVu Sans if Arial is unavailable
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
})

sns.set_theme(style="whitegrid", context="paper")
```

Use consistent method colors:

```python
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
```

Use short display names in figures:

```text
Original
PCA
SVD
UMAP
MLP AE
Denoising AE
Sparse AE
Residual AE
Regularized AE
```

Use clean labels:

```text
RMSE ↓
MAE ↓
R² ↑
R² retained (%) ↑
RMSE increase (%) ↓
MAE increase (%) ↓
```

Design rules:

- white background,
- no 3D plots,
- no decorative effects,
- clear legends,
- readable axis labels,
- consistent colors across all figures,
- no overcrowded labels,
- prefer faceted plots for endpoint-level comparisons.

---

# Required Figures

## Figure 1 — Experimental Pipeline

Create a flow diagram:

```text
SMILES
  → RDKit descriptors
  → fold-wise preprocessing
  → descriptor transformation
       ├─ original
       ├─ PCA
       ├─ SVD
       ├─ UMAP
       └─ autoencoders
  → XGBoost regression
  → RMSE / MAE / R²
```

Save as:

```text
fig01_experimental_pipeline.png/svg/pdf
```

Use matplotlib boxes and arrows. Do not require Graphviz.

---

## Figure 2 — Original Baseline by Endpoint

Create a barplot of the original baseline.

Source:

```text
results2.txt
method == original
```

Panels:

- RMSE
- MAE
- R²

Include standard deviation as error bars.

Save as:

```text
fig02_original_baseline_by_endpoint.png/svg/pdf
```

Expected interpretation:

- The original RDKit descriptor baseline is the best absolute predictor.
- RMSE should not be compared directly across endpoints because endpoints have different scales.

---

## Figure 3 — Best Compressed Method per Endpoint

Select the best compressed configuration per endpoint by lowest RMSE.

Create a two-panel plot:

1. RMSE increase %
2. R² retained %

Include method and number of components.

Save as:

```text
fig03_best_compressed_per_endpoint.png/svg/pdf
```

---

## Figure 4 — Top 3 Compressed Configurations per Endpoint

Create a dotplot showing the top 3 compressed configurations for each endpoint.

- y-axis: method + components
- x-axis: RMSE increase %
- color: method
- facet: endpoint

Save as:

```text
fig04_top3_compressed_configs.png/svg/pdf
```

---

## Figure 5 — Compression–Performance Trade-Off

This is one of the most important figures.

For each endpoint:

- x-axis: number of components `[2, 4, 8, 16, 32, 64, 128]`
- y-axis: RMSE increase %
- color: method
- facet: endpoint

Exclude `original` from the x-axis, but add a horizontal line at `0%` as the original baseline.

Save as:

```text
fig05_rmse_increase_vs_components.png/svg/pdf
```

---

## Figure 6 — R² Retained vs Components

Similar to Figure 5, but:

- y-axis: R² retained %
- horizontal line at 100%
- optional horizontal line at 90%

Save as:

```text
fig06_r2_retained_vs_components.png/svg/pdf
```

---

## Figure 7 — MAE Increase vs Components

Similar to Figure 5, but using:

```text
MAE increase %
```

Save as:

```text
fig07_mae_increase_vs_components.png/svg/pdf
```

---

## Figure 8 — Method-Level Summary

For each method:

1. select the best component size per endpoint,
2. aggregate across endpoints.

Create a multi-panel figure:

- Avg RMSE increase %
- Avg R² retained %
- Endpoint wins
- Avg best components

Save as:

```text
fig08_method_level_summary.png/svg/pdf
```

Expected interpretation:

- SVD/PCA are strong baselines.
- Denoising AE is competitive.
- UMAP performs worst.

---

## Figure 9 — Runtime Comparison

Use available runtime columns:

```text
fit_time_mean
predict_time_mean
total_time_mean
pca_fit_time_mean
svd_fit_time_mean
umap_fit_time_mean
ae_train_time_mean
```

Create:

1. runtime by method,
2. runtime vs components if possible.

Save as:

```text
fig09_runtime_by_method.png/svg/pdf
fig09b_runtime_vs_components.png/svg/pdf
```

---

## Figure 10 — Strict Acceptability Heatmap

Create a heatmap:

- rows: endpoint
- columns: method
- value: number of configurations where `acceptable_strict == True`

Save as:

```text
fig10_strict_acceptability_heatmap.png/svg/pdf
```

Expected interpretation:

- UMAP should have zero strict-acceptable configurations.
- PCA/SVD should appear as strong classical baselines.

---

## Figure 11 — t-SNE of Original Descriptors

Generate t-SNE using original descriptor values.

Requirements:

1. Search for the original descriptor matrix.
2. Use numeric descriptor columns only.
3. Exclude non-feature columns such as:

```text
SMILES
label
target
target_column
category
method
run_id
run_name
```

Preprocessing:

- impute missing values with median,
- use raw descriptors,
- do not apply symlog,
- do not standardize unless t-SNE fails due to numerical instability.

Suggested t-SNE parameters:

```python
TSNE(
    n_components=2,
    perplexity=min(30, max(5, n_samples // 20)),
    learning_rate="auto",
    init="pca",
    random_state=42,
    n_iter=1000
)
```

Save as:

```text
fig11_tsne_original_descriptors.png/svg/pdf
```


---

## Figure 12 — t-SNE after Symlog Preprocessing

Apply symlog transformation:

```python
X_symlog = np.sign(X) * np.log1p(np.abs(X))
```

Then generate t-SNE.

Save as:

```text
fig12_tsne_symlog_descriptors.png/svg/pdf
```

Purpose:

- reduce the effect of heavy tails and extreme descriptor magnitudes,
- inspect whether global structure changes after range compression.

---

## Figure 13 — t-SNE after Symlog + Standardization

Pipeline:

```text
raw descriptors
→ symlog transform
→ StandardScaler
→ t-SNE
```

Save as:

```text
fig13_tsne_symlog_standardized_descriptors.png/svg/pdf
```

This is likely the most defensible t-SNE preprocessing version for the paper.

---

## Figure 14 — PCA 2D Projection: Preprocessing Comparison

Create a 3-panel PCA 2D comparison:

1. raw descriptors,
2. symlog descriptors,
3. symlog + standardized descriptors.

Save as:

```text
fig14_pca2d_preprocessing_comparison.png/svg/pdf
```

---

## Figure 15 — PCA/SVD Explained Variance

For PCA and SVD, plot:

- x-axis: components
- y-axis: explained variance ratio sum
- color: method
- facet: endpoint

Use columns:

```text
pca_explained_variance_ratio_sum_mean
svd_explained_variance_ratio_sum_mean
```

Save as:

```text
fig15_explained_variance_pca_svd.png/svg/pdf
```

---

## Figure 16 — Autoencoder Reconstruction vs Predictive Performance

For autoencoders:

- x-axis: `reconstruction_loss_mean` or `validation_loss_mean`
- y-axis: RMSE increase % or R² retained %
- color: AE type
- facet: endpoint

Save as:

```text
fig16_ae_reconstruction_vs_prediction.png/svg/pdf
```

Expected interpretation:

- Better reconstruction does not necessarily imply better predictive performance.

---

## Figure 17 — Prediction and Residual Plots

If `predictions.csv` files are available, create for each endpoint and best compressed method:

1. y_true vs y_pred scatter,
2. residuals vs y_true,
3. residual distribution.

Save as:

```text
fig17_predictions_original_vs_best_compressed_<endpoint>.png/svg/pdf
fig17b_residuals_<endpoint>.png/svg/pdf
```

If prediction files are missing, do not generate fake data. Report the omission.

---

## Figure 18 — Method Ranking Heatmap

Create a ranking heatmap using RMSE increase %.

- rows: endpoint
- columns: method
- value: ranking of the best component per method
- lower rank = better

Save as:

```text
fig18_method_ranking_heatmap.png/svg/pdf
```

---

## Figure 19 — Pareto Plot: Compression vs Performance

For each endpoint:

- x-axis: compression ratio or components / original descriptor dimension
- y-axis: RMSE increase %
- color: method
- point size: R² retained %

If original descriptor dimension is unavailable, report this limitation.

Save as:

```text
fig19_pareto_compression_vs_performance.png/svg/pdf
```

---

## Figure 20 — Final Main Summary Panel

Create a 4-panel summary figure:

A. Best compressed method per endpoint  
B. RMSE increase vs components  
C. R² retained vs components  
D. Method-level average degradation  

Save as:

```text
fig20_main_summary_panel.png/svg/pdf
```

This can be the main figure of the paper.

---

# Rules for t-SNE and Embedding Figures

## Feature detection

Use numeric columns only and exclude:

```text
SMILES
label
target
target_column
category
method
run_id
run_name
```

## Preprocessing matrices

Create:

```python
X_raw = X.copy()
X_symlog = np.sign(X) * np.log1p(np.abs(X))
X_symlog_std = StandardScaler().fit_transform(X_symlog)
```

Optionally also create:

```python
X_std = StandardScaler().fit_transform(X)
```

## Missing values

Use median imputation:

```python
SimpleImputer(strategy="median")
```

## Large datasets

If the dataset has more than 5000 samples:

- sample stratified by endpoint/category if possible,
- otherwise sample randomly with `random_state=42`.

---

# Save Function

Implement a reusable save function:

```python
def save_figure(fig, name):
    for ext in ["png", "svg", "pdf"]:
        out = FIG_DIR / ext / f"{name}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
```

Avoid spaces in file names.

---

# Required Final Report

Generate:

```text
outputs/reports/paper_figures_report.md
```

It must include:

- figures generated,
- figures skipped,
- reason for skipping,
- files used,
- columns used,
- recommendations for the paper,
- interpretation warnings.

Also create:

```text
outputs/reports/figure_captions.md
```

with preliminary captions for each figure.

---

# Expected Scientific Interpretation

The report should help support these conclusions:

1. The original RDKit descriptor baseline is the strongest absolute predictor.
2. SVD and PCA preserve much of the predictive signal.
3. Denoising AE is competitive in more difficult or noisy endpoints.
4. UMAP is not a strong downstream predictive representation in this setup.
5. Extreme compression to 2–16 dimensions often degrades performance too much.
6. The practical compression range is usually 32–128 components.
7. Autoencoder reconstruction quality does not necessarily imply better downstream prediction.
8. t-SNE and PCA visualizations are exploratory, not primary predictive evidence.

---

# Expected Deliverables

At the end, deliver:

```text
scripts/generate_paper_figures.py
outputs/figures/paper/png/*.png
outputs/figures/paper/svg/*.svg
outputs/figures/paper/pdf/*.pdf
outputs/reports/figure_manifest.csv
outputs/reports/figure_manifest.md
outputs/reports/paper_figures_report.md
outputs/reports/figure_captions.md
```

---

# Suggested Captions

## Compression–Performance Trade-Off

**Figure X. Compression–performance trade-off across ADMET regression endpoints.** RMSE increase relative to the original RDKit descriptor baseline is shown as a function of latent dimensionality. Lower values indicate smaller degradation under compression. Linear methods, particularly TruncatedSVD and PCA, preserve predictive performance more reliably than UMAP, while denoising autoencoders are competitive in selected endpoints.

## t-SNE Visualization

**Figure X. t-SNE visualization of RDKit descriptor space under different preprocessing schemes.** Descriptor matrices are visualized using t-SNE before and after symlog transformation and standardization. These visualizations are exploratory and should not be interpreted as direct evidence of predictive performance.

## R² Retained

**Figure X. Predictive signal retained after descriptor compression.** R² retained is computed as the ratio between compressed-model R² and original-baseline R². Values closer to 100% indicate stronger preservation of baseline predictive signal.

## Runtime

**Figure X. Runtime comparison across descriptor compression methods.** Runtime is compared across classical and neural dimensionality-reduction methods. Autoencoder-based methods include training and transformation time, while PCA, SVD, and UMAP include fit/transform time when available.

---

# Final Instruction

Generate the figures reproducibly, do not fabricate missing data, and prioritize scientific clarity over decorative design. The final output should be suitable for a conference or journal paper written in Word or Markdown, without requiring LaTeX.

