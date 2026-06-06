"""
Centralized path management for the project.

All paths should be defined here and imported elsewhere.
Avoid hardcoding paths in scripts.
"""

from pathlib import Path


# -----------------------------
# Root paths
# -----------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"
SPLITS_DIR = DATA_DIR / "splits"

OUTPUTS_DIR = ROOT_DIR / "outputs"

RUNS_DIR = OUTPUTS_DIR / "runs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = OUTPUTS_DIR / "models"
LOGS_DIR = OUTPUTS_DIR / "logs"
REPORTS_DIR = OUTPUTS_DIR / "reports"
REPRESENTATIONS_DIR = OUTPUTS_DIR / "representations"


# -----------------------------
# Input files
# -----------------------------

DESCRIPTORS_FILE = RAW_DIR / "molecules_descriptors.csv"
ENDPOINTS_FILE = RAW_DIR / "molecules_endpoints.csv"


# -----------------------------
# Utility functions
# -----------------------------

def ensure_directories():
	"""
	Ensure all required directories exist.
	"""
	dirs = [
        RAW_DIR,
        PROCESSED_DIR,
        INTERIM_DIR,
        SPLITS_DIR,
        RUNS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        LOGS_DIR,
        REPORTS_DIR,
        REPRESENTATIONS_DIR,
	]

	for d in dirs:
		d.mkdir(parents=True, exist_ok=True)

