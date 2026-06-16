#!/usr/bin/env bash
set -euo pipefail

# Run all dimensionality-reduction experiments for selected regression ADMET endpoints.
#
# Usage:
#   scripts/run_all_regression_endpoints.sh
#
# Optional environment variables:
#   SLEEP_BETWEEN_RUNS_SECONDS=60 scripts/run_all_regression_endpoints.sh
#   SLEEP_BETWEEN_ENDPOINTS_SECONDS=120 scripts/run_all_regression_endpoints.sh
#   RESTORE_CONFIG_ON_EXIT=1 scripts/run_all_regression_endpoints.sh
#
# Notes:
# - The script updates TARGET_COLUMN in src/config/experiment_config.py.
# - It validates that each endpoint exists and has non-null rows.
# - If endpoint validation fails, no experiments for that endpoint run.
# - If any experiment fails, the script stops immediately.
# - The original experiment_config.py is restored on exit by default.

# -----------------------------------------------------------------------------
# Pretty logging
# -----------------------------------------------------------------------------

GREEN="\033[0;32m"
RED="\033[0;31m"
YELLOW="\033[1;33m"
BLUE="\033[0;34m"
NC="\033[0m"

info() { echo -e "${BLUE}INFO${NC} $1"; }
warn() { echo -e "${YELLOW}WARN${NC} $1"; }
pass() { echo -e "${GREEN}PASS${NC} $1"; }
fail() { echo -e "${RED}FAIL${NC} $1"; exit 1; }

# -----------------------------------------------------------------------------
# Project root detection
# -----------------------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_project_root() {
  local dir="$SCRIPT_DIR"
  while [[ "$dir" != "/" ]]; do
	if [[ -d "$dir/src" && -d "$dir/data" && -d "$dir/agent-docs" ]]; then
  	echo "$dir"
  	return 0
	fi
	dir="$(dirname "$dir")"
  done
  return 1
}

PROJECT_ROOT="$(find_project_root)"
if [[ -z "${PROJECT_ROOT:-}" ]]; then
  fail "Could not locate project root. Expected folders: src/, data/, agent-docs/."
fi

cd "$PROJECT_ROOT"

info "Project root: $PROJECT_ROOT"

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

CONFIG_FILE="src/config/experiment_config.py"
ENDPOINTS_FILE="data/raw/molecules_endpoints.csv"

SLEEP_BETWEEN_RUNS_SECONDS="${SLEEP_BETWEEN_RUNS_SECONDS:-30}"
SLEEP_BETWEEN_ENDPOINTS_SECONDS="${SLEEP_BETWEEN_ENDPOINTS_SECONDS:-30}"
RESTORE_CONFIG_ON_EXIT="${RESTORE_CONFIG_ON_EXIT:-1}"

# Recommended regression endpoints across ADMET categories.
ENDPOINTS=(
  # "Absorption_Solubility_AqSolDB"
  "Distribution_PPBR_AZ"
  # "Metabolism_CYP2D6_Veith" # TODO: NOT ADD, BINARY CLASSIFICATION
  # "Excretion_Clearance_Microsome_AZ"
  # "Toxicity_LD50_Zhu"
)

if [[ ! -f "$CONFIG_FILE" ]]; then
  fail "Config file not found: $CONFIG_FILE"
fi

if [[ ! -f "$ENDPOINTS_FILE" ]]; then
  fail "Endpoints file not found: $ENDPOINTS_FILE"
fi

CONFIG_BACKUP="${CONFIG_FILE}.bak.batch_endpoints"

cp "$CONFIG_FILE" "$CONFIG_BACKUP"
info "Config backup created: $CONFIG_BACKUP"

restore_config() {
  if [[ "${RESTORE_CONFIG_ON_EXIT}" == "1" ]]; then
	warn "Restoring original experiment_config.py"
	cp "$CONFIG_BACKUP" "$CONFIG_FILE"
  else
	warn "Leaving experiment_config.py with the last processed endpoint."
	info "To restore manually: cp $CONFIG_BACKUP $CONFIG_FILE"
  fi
}

trap restore_config EXIT

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

endpoint_slug() {
  echo "$1" \
	| tr '[:upper:]' '[:lower:]' \
	| sed -E 's/[^a-z0-9]+/_/g; s/^_+//; s/_+$//'
}

update_target_column() {
  local endpoint="$1"

  info "Updating TARGET_COLUMN to: $endpoint"

  python - <<PY
from pathlib import Path
import re

config_path = Path("$CONFIG_FILE")
endpoint = "$endpoint"

text = config_path.read_text(encoding="utf-8")

pattern = r'^(TARGET_COLUMN\s*=\s*).*$'
replacement = rf'\1"{endpoint}"  # Adjust if dataset uses different column name'

new_text, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)

if count != 1:
	raise RuntimeError(
    	f"Expected to replace exactly one TARGET_COLUMN line, replaced {count}."
	)

config_path.write_text(new_text, encoding="utf-8")
print(f"TARGET_COLUMN updated to: {endpoint}")
PY

  pass "TARGET_COLUMN updated"
}

validate_endpoint_header_grep_style() {
  local endpoint="$1"

  info "Checking endpoint exists in CSV header: $endpoint"

  if ! head -n 1 "$ENDPOINTS_FILE" | tr ',' '\n' | grep -Fxq "$endpoint"; then
	echo
	warn "Endpoint not found in header. Available endpoint columns:"
	head -n 1 "$ENDPOINTS_FILE" | tr ',' '\n' | sed 's/^/  - /'
	echo
	fail "Endpoint does not exist: $endpoint"
  fi

  pass "Endpoint exists in header"
}

validate_endpoint_python() {
  local endpoint="$1"

  info "Validating endpoint values with pandas: $endpoint"

  python - <<PY
import pandas as pd
from pathlib import Path

endpoint = "$endpoint"
endpoints_file = Path("$ENDPOINTS_FILE")

df = pd.read_csv(endpoints_file)

if endpoint not in df.columns:
	raise SystemExit(f"Endpoint not found: {endpoint}")

non_null = int(df[endpoint].notna().sum())
total = int(len(df))
nulls = total - non_null

print(f"Endpoint: {endpoint}")
print(f"Total rows: {total}")
print(f"Non-null rows: {non_null}")
print(f"Null rows: {nulls}")

if non_null == 0:
	raise SystemExit(f"Endpoint exists but has zero non-null rows: {endpoint}")
PY

  pass "Endpoint has usable non-null values"
}

validate_project_pipeline() {
  local endpoint="$1"

  info "Validating project pipeline sees configured endpoint: $endpoint"

  python - <<PY
from src.data.load_data import load_raw_data
from src.data.select_endpoint import select_default_endpoint_dataset
from src.config.experiment_config import TARGET_COLUMN

descriptors, endpoints = load_raw_data()
X, y = select_default_endpoint_dataset(descriptors, endpoints)

print(f"Configured TARGET_COLUMN: {TARGET_COLUMN}")
print(f"X shape after endpoint selection: {X.shape}")
print(f"y shape after endpoint selection: {y.shape}")
print(f"y missing values: {y.isna().sum()}")

if TARGET_COLUMN != "$endpoint":
	raise SystemExit(
    	f"Config mismatch. Expected {'$endpoint'}, got {TARGET_COLUMN}"
	)

if len(X) == 0 or len(y) == 0:
	raise SystemExit("Selected endpoint produced empty X/y.")
PY

  pass "Project pipeline validation succeeded"
}

pause_for_ram() {
  local seconds="$1"
  local reason="$2"

  if [[ "$seconds" -gt 0 ]]; then
	warn "Sleeping ${seconds}s: $reason"
	sleep "$seconds"
  fi
}

run_cmd() {
  local name="$1"
  shift

  echo
  info "Running: $name"
  echo "Command: $*"

  "$@"

  pass "$name completed"

  pause_for_ram "$SLEEP_BETWEEN_RUNS_SECONDS" "allow memory/process cleanup between experiments"
}

run_all_methods_for_endpoint() {
  local endpoint="$1"
  local slug="$2"

  info "Starting full experiment suite for endpoint: $endpoint"
  info "Endpoint slug: $slug"

  run_cmd "original | $endpoint" \
	python -m src.dimensionality_reduction.original_run \
  	--run-name "full_original_${slug}"

  run_cmd "pca | $endpoint" \
	python -m src.dimensionality_reduction.pca_run \
  	--run-name "full_pca_${slug}"

  run_cmd "umap | $endpoint" \
	python -m src.dimensionality_reduction.umap_run \
  	--run-name "full_umap_${slug}"

  run_cmd "svd | $endpoint" \
	python -m src.dimensionality_reduction.svd_run \
  	--run-name "full_svd_${slug}"

  run_cmd "autoencoder mlp | $endpoint" \
	python -m src.dimensionality_reduction.autoencoder_run \
  	--run-name "ae_mlp_${slug}" \
  	--ae-types mlp

  run_cmd "autoencoder denoising | $endpoint" \
	python -m src.dimensionality_reduction.autoencoder_run \
  	--run-name "ae_denoising_${slug}" \
  	--ae-types denoising

  run_cmd "autoencoder sparse | $endpoint" \
	python -m src.dimensionality_reduction.autoencoder_run \
  	--run-name "ae_sparse_${slug}" \
  	--ae-types sparse

  run_cmd "autoencoder residual | $endpoint" \
	python -m src.dimensionality_reduction.autoencoder_run \
  	--run-name "ae_residual_${slug}" \
  	--ae-types residual

  run_cmd "autoencoder regularized | $endpoint" \
	python -m src.dimensionality_reduction.autoencoder_run \
  	--run-name "ae_regularized_${slug}" \
  	--ae-types regularized

  pass "All methods completed for endpoint: $endpoint"
}

# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------

info "Endpoints to process:"
for endpoint in "${ENDPOINTS[@]}"; do
  echo "  - $endpoint"
done

for endpoint in "${ENDPOINTS[@]}"; do
  echo
  echo "======================================================================"
  info "Processing endpoint: $endpoint"
  echo "======================================================================"

  slug="$(endpoint_slug "$endpoint")"

  validate_endpoint_header_grep_style "$endpoint"
  validate_endpoint_python "$endpoint"
  update_target_column "$endpoint"
  validate_project_pipeline "$endpoint"

  run_all_methods_for_endpoint "$endpoint" "$slug"

  pause_for_ram "$SLEEP_BETWEEN_ENDPOINTS_SECONDS" "allow memory/process cleanup between endpoints"
done

echo
pass "All endpoint experiment batches completed successfully"

