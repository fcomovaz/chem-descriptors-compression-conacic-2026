#!/usr/bin/env bash
set -u

# Smoke tests for src/dimensionality_reduction/original_run.py.
# This script runs a minimal 1-fold original baseline experiment.
# It creates real smoke-test artifacts under outputs/runs/ and updates outputs/metrics/experiment_registry.csv.
# Run from anywhere inside the repository.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_project_root() {
  local dir="$SCRIPT_DIR"
  while [[ "$dir" != "/" ]]; do
    if [[ -d "$dir/src" && -d "$dir/agent-docs" ]]; then
      echo "$dir"
      return 0
    fi
    dir="$(dirname "$dir")"
  done
  return 1
}

PROJECT_ROOT="$(find_project_root)"
if [[ -z "${PROJECT_ROOT:-}" ]]; then
  echo "FAIL Could not locate project root. Expected folders: src/ and agent-docs/."
  exit 1
fi

cd "$PROJECT_ROOT" || exit 1

GREEN="\033[0;32m"
RED="\033[0;31m"
YELLOW="\033[1;33m"
BLUE="\033[0;34m"
NC="\033[0m"

pass() { echo -e "${GREEN}PASS${NC} $1"; }
fail() { echo -e "${RED}FAIL${NC} $1"; exit 1; }
info() { echo -e "${BLUE}INFO${NC} $1"; }
warn() { echo -e "${YELLOW}WARN${NC} $1"; }

run_test() {
  local name="$1"
  local cmd="$2"
  echo -e "\n${BLUE}==>${NC} $name"
  if bash -lc "$cmd"; then
    pass "$name"
  else
    fail "$name"
  fi
}

latest_run_dir() {
  find outputs/runs -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-
}

info "Project root: $PROJECT_ROOT"
warn "This script creates smoke-test artifacts under outputs/runs and may update outputs/metrics/experiment_registry.csv."

run_test "Import original_run module safely" \
  'python -c "from src.dimensionality_reduction.original_run import run_original_baseline; print(\"original_run import ok\")"'

run_test "Original run CLI help" \
  'python -m src.dimensionality_reduction.original_run --help >/tmp/original_run_help.txt && head -n 20 /tmp/original_run_help.txt'

BEFORE_LATEST="$(latest_run_dir || true)"
info "Latest run before smoke test: ${BEFORE_LATEST:-none}"

run_test "Run original baseline smoke experiment with one fold" \
  'python -m src.dimensionality_reduction.original_run --max-folds 1 --run-name smoke_original'

AFTER_LATEST="$(latest_run_dir || true)"
info "Latest run after smoke test: ${AFTER_LATEST:-none}"

if [[ -z "${AFTER_LATEST:-}" ]]; then
  fail "No run directory found after original_run smoke test."
fi

if [[ -n "${BEFORE_LATEST:-}" && "$AFTER_LATEST" == "$BEFORE_LATEST" ]]; then
  warn "Latest run directory did not change. This may be acceptable only if the script reused an existing run_id, but that is not expected."
fi

run_test "Validate required original run output files" \
  "python - <<'PY'
from pathlib import Path
import pandas as pd

run_dir = Path('${AFTER_LATEST}')
print('run_dir=', run_dir)
required = [
    'config.json',
    'fold_metrics.csv',
    'summary_metrics.json',
    'run.log',
    'metadata.json',
]
missing = [name for name in required if not (run_dir / name).exists()]
if missing:
    raise AssertionError(f'Missing required files: {missing}')

fold_metrics = pd.read_csv(run_dir / 'fold_metrics.csv')
print('fold_metrics_shape=', fold_metrics.shape)
print('fold_metrics_columns=', fold_metrics.columns.tolist())
if fold_metrics.empty:
    raise AssertionError('fold_metrics.csv is empty')

required_columns = ['method', 'repeat', 'fold', 'rmse', 'mae', 'r2']
missing_columns = [col for col in required_columns if col not in fold_metrics.columns]
if missing_columns:
    raise AssertionError(f'Missing required fold metric columns: {missing_columns}')

print('required output files and fold metrics validated')
PY"

run_test "Validate registry file exists" \
  'python - <<"PY"
from pathlib import Path
registry = Path("outputs/metrics/experiment_registry.csv")
print("registry=", registry)
if not registry.exists():
    raise AssertionError("experiment_registry.csv does not exist")
print("registry exists")
PY'

if [[ "${RUN_ORIGINAL_PREDICTION_TEST:-0}" == "1" ]]; then
  run_test "Run original baseline smoke experiment with predictions" \
    'python -m src.dimensionality_reduction.original_run --max-folds 1 --run-name smoke_original_predictions --save-predictions'

  PRED_RUN_DIR="$(latest_run_dir || true)"
  info "Latest prediction run directory: ${PRED_RUN_DIR:-none}"

  run_test "Validate prediction output exists" \
    "python - <<'PY'
from pathlib import Path
run_dir = Path('${PRED_RUN_DIR}')
pred_files = list(run_dir.glob('predictions_repeat*_fold*.csv'))
print('prediction_files=', [p.name for p in pred_files])
if not pred_files:
    raise AssertionError('No prediction files were created despite --save-predictions')
PY"
else
  warn "Skipping prediction-saving smoke test. Run with RUN_ORIGINAL_PREDICTION_TEST=1 to enable."
fi

pass "All original_run smoke tests completed"


