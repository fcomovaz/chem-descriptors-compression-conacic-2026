"""
Global experiment configuration.

This file defines:
- random seeds
- CV strategy
- dimensionality grid
- active methods
- metrics
"""

# -----------------------------
# Reproducibility
# -----------------------------

RANDOM_SEED = 42


# -----------------------------
# Dataset configuration
# -----------------------------

TARGET_COLUMN = "Absorption_Solubility_AqSolDB"  # Adjust if dataset uses different column name
SMILES_COLUMN = "SMILES"


# -----------------------------
# Feature processing
# -----------------------------

APPLY_SIGNED_LOG1P = True
REMOVE_ZERO_VARIANCE = True
APPLY_STANDARD_SCALING = True


# -----------------------------
# Dimensionality grid
# -----------------------------

N_COMPONENTS_GRID = [2, 4, 8, 16, 32, 64, 128]


# -----------------------------
# Methods
# -----------------------------

CONFERENCE_METHODS = [
	"original",
	"pca",
	"umap",
	"autoencoder",
]

EXTENDED_METHODS = [
	"svd",
	"vae",
	"transformer_autoencoder",
]


# -----------------------------
# Cross-validation
# -----------------------------

CV_N_SPLITS = 4
CV_N_REPEATS = 2


# -----------------------------
# Model configuration
# -----------------------------

XGBOOST_PARAMS = {
	"n_estimators": 300,
	"learning_rate": 0.05,
	"max_depth": 6,
	"subsample": 0.8,
	"colsample_bytree": 0.8,
	"random_state": RANDOM_SEED,
	"n_jobs": -1,
}


# -----------------------------
# Metrics
# -----------------------------

PRIMARY_METRIC = "rmse"

METRICS = [
	"rmse",
	"mae",
	"r2",
]


# -----------------------------
# Runtime tracking
# -----------------------------

TRACK_TIMING = True


# -----------------------------
# Autoencoder config (lightweight for speed)
# -----------------------------

AUTOENCODER_CONFIG = {
	"epochs": 50,
	"batch_size": 256,
	"early_stopping_patience": 5,
	"learning_rate": 1e-3,
}


# -----------------------------
# UMAP config (baseline defaults)
# -----------------------------

UMAP_CONFIG = {
	"n_neighbors": 15,
	"min_dist": 0.1,
	"metric": "euclidean",
	"random_state": RANDOM_SEED,
}


# -----------------------------
# Modes (important for speed control)
# -----------------------------

QUICK_MODE = False

if QUICK_MODE:
	CV_N_SPLITS = 3
	CV_N_REPEATS = 1
	N_COMPONENTS_GRID = [4, 8, 16, 32]


# -----------------------------
# Logging
# -----------------------------

VERBOSE = True
SAVE_PREDICTIONS = True
SAVE_MODELS = True

