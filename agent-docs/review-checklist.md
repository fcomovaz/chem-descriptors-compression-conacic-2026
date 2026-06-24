# Review Checklist — Figure Generation Pipeline

## Data inventory

| File | Status | Notes |
|---|---|---|
| `outputs/metrics/summary_metrics_long.csv` | OK | 228 rows, main metrics source |
| `outputs/metrics/tolerance_analysis.csv` | OK | Has `acceptable_strict`, deltas, percentages |
| `outputs/metrics/minimal_acceptable_representations.csv` | OK | Best per endpoint/method |
| `data/raw/molecules_descriptors.csv` | OK | 46251 rows, 217 descriptor columns + SMILES |
| `data/raw/molecules_endpoints.csv` | OK | Endpoint labels |
| `results2.txt` | MISSING | Referenced in current-task.md but not found |
| `outputs/representations/` | EMPTY | No compressed representation files |
| `outputs/runs/*/predictions.csv` | MISSING | No prediction files found |

---

## Infrastructure tasks

- [ ] **T01** Create `scripts/` folder
- [ ] **T02** Create `outputs/figures/paper/` with subfolders `png/`, `svg/`, `pdf/`
- [ ] **T03** Create `outputs/reports/` folder

---

## Script tasks

### A. Core script setup

- [ ] **T04** Create `scripts/generate_paper_figures.py` with:
  - Imports, rcParams, METHOD_COLORS, DISPLAY_NAMES
  - `save_figure()` helper
  - Data loading from `summary_metrics_long.csv` and `tolerance_analysis.csv`
  - Derived columns: `rmse_increase_pct`, `mae_increase_pct`, `r2_retained_pct`
  - Component ordering: `[2, 4, 8, 16, 32, 64, 128]`
  - Endpoint short names mapping

### B. Figures (20 total)

- [ ] **T05** Figure 1 — Experimental Pipeline (flow diagram, matplotlib boxes+arrows)
- [ ] **T06** Figure 2 — Original Baseline by Endpoint (barplot: RMSE, MAE, R² with std error bars)
- [ ] **T07** Figure 3 — Best Compressed Method per Endpoint (2-panel: RMSE increase %, R² retained %)
- [ ] **T08** Figure 4 — Top 3 Compressed Configs per Endpoint (dotplot, faceted)
- [ ] **T09** Figure 5 — RMSE Increase vs Components (line plot, faceted, horizontal line at 0%)
- [ ] **T10** Figure 6 — R² Retained vs Components (line plot, faceted, horizontal line at 100%)
- [ ] **T11** Figure 7 — MAE Increase vs Components (line plot, faceted)
- [ ] **T12** Figure 8 — Method-Level Summary (multi-panel: avg RMSE increase, avg R² retained, wins, avg best components)
- [ ] **T13** Figure 9 — Runtime by Method (barplot)
- [ ] **T14** Figure 9b — Runtime vs Components (line plot, if runtime data available per component)
- [ ] **T15** Figure 10 — Strict Acceptability Heatmap (from `tolerance_analysis.csv`)
- [ ] **T16** Figure 11 — t-SNE Original Descriptors (from `molecules_descriptors.csv`, raw, median impute)
- [ ] **T17** Figure 12 — t-SNE Symlog Descriptors (symlog transform then t-SNE)
- [ ] **T18** Figure 13 — t-SNE Symlog + Standardized (symlog → StandardScaler → t-SNE)
- [ ] **T19** Figure 14 — PCA 2D Preprocessing Comparison (3-panel: raw, symlog, symlog+std)
- [ ] **T20** Figure 15 — PCA/SVD Explained Variance (line plot, faceted by endpoint)
- [ ] **T21** Figure 16 — AE Reconstruction vs Prediction (scatter: reconstruction_loss vs RMSE increase %, faceted)
- [ ] **T22** Figure 17 — Prediction & Residual Plots (**SKIP** — no predictions.csv files)
- [ ] **T23** Figure 18 — Method Ranking Heatmap (ranking by RMSE increase %, lower = better)
- [ ] **T24** Figure 19 — Pareto Plot (compression ratio vs RMSE increase %, point size = R² retained)
- [ ] **T25** Figure 20 — Final Main Summary Panel (4-panel: A best compressed, B RMSE vs comps, C R² vs comps, D avg degradation)

### C. Reports

- [ ] **T26** Generate `outputs/reports/figure_manifest.csv` (figure name, source, columns, endpoint, method, script, date, interpretation)
- [ ] **T27** Generate `outputs/reports/figure_manifest.md` (same as CSV but markdown)
- [ ] **T28** Generate `outputs/reports/paper_figures_report.md` (figures generated, skipped, reasons, files used, recommendations, warnings)
- [ ] **T29** Generate `outputs/reports/figure_captions.md` (preliminary captions per figure)

---

## Data dependencies & caveats

| Task | Dependency | Caveat |
|---|---|---|
| Fig 11–13 (t-SNE) | `molecules_descriptors.csv` | Large dataset (46k rows) — subsample to 5000 max, stratified if possible |
| Fig 14 (PCA 2D) | `molecules_descriptors.csv` | Same subsample strategy |
| Fig 17 (predictions) | `predictions.csv` | **MISSING** — skip entirely, report in manifest |
| Fig 9b (runtime vs comps) | `summary_metrics_long.csv` | Runtime columns exist for fit/predict/total — check if per-component breakdown available |
| Fig 10 (acceptability) | `tolerance_analysis.csv` | Has `acceptable_strict` column — use this |
| Fig 19 (Pareto) | Original descriptor dimension | 217 descriptors from `molecules_descriptors.csv` header |

---

## Style requirements (enforce in script)

- `text.usetex = False` (no LaTeX)
- Font: Arial fallback DejaVu Sans
- Font size: 9pt body, 10pt titles, 8pt ticks/legend
- Line width: 1.6
- Axes linewidth: 0.8
- DPI: 300
- Save bbox: tight, pad 0.03
- PDF fonttype: 42, SVG fonttype: none
- White background, no 3D, no decorative effects
- Consistent METHOD_COLORS across all figures
- Short display names (Original, PCA, SVD, UMAP, MLP AE, Denoising AE, Sparse AE, Residual AE, Regularized AE)
- Labels: RMSE ↓, MAE ↓, R² ↑, R² retained (%) ↑, RMSE increase (%) ↓, MAE increase (%) ↓

---

## Key scientific claims to support visually

1. Original descriptors = strongest absolute predictor
2. SVD/PCA = strong linear baselines, preserve signal well
3. Denoising AE = competitive for excretion + toxicity
4. UMAP = weak as predictive representation
5. Sweet spot: 32–128 components (2–16 too aggressive)
6. Runtime/complexity differ across methods
7. AE reconstruction ≠ downstream prediction quality

---

## Execution order (suggested)

1. T01–T03: create folders
2. T04: core script with imports, styles, data loading, helpers
3. T05–T09: core figures (pipeline, baseline, best, top3, trade-offs)
4. T10–T15: secondary figures (R², MAE, method summary, runtime, acceptability)
5. T16–T19: embedding visualizations (t-SNE, PCA 2D)
6. T20–T21: explained variance, AE reconstruction
7. T22: skip (no predictions)
8. T23–T25: ranking, pareto, final panel
9. T26–T29: reports and captions

---

## Sign-off

| Step | Done? | Notes |
|---|---|---|
| Folders created | | |
| Script written | | |
| Figs 1–5 | | |
| Figs 6–10 | | |
| Figs 11–15 | | |
| Figs 16–20 | | |
| Reports generated | | |
| All PNG/SVG/PDF exported | | |
