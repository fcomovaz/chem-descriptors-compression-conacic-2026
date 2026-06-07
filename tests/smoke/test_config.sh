#!/usr/bin/env bash
set -u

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

info "Project root: $PROJECT_ROOT"

run_test "Import config paths" \
  'python -c "from src.config.paths import ROOT_DIR, DESCRIPTORS_FILE, ENDPOINTS_FILE; print(ROOT_DIR); print(DESCRIPTORS_FILE); print(ENDPOINTS_FILE)"'

run_test "Raw data files exist" \
  'python -c "from src.config.paths import DESCRIPTORS_FILE, ENDPOINTS_FILE; print(\"descriptors_exists=\", DESCRIPTORS_FILE.exists()); print(\"endpoints_exists=\", ENDPOINTS_FILE.exists()); assert DESCRIPTORS_FILE.exists(); assert ENDPOINTS_FILE.exists()"'

run_test "Import experiment config" \
  'python -c "from src.config.experiment_config import TARGET_COLUMN, SMILES_COLUMN, CV_N_SPLITS, CV_N_REPEATS, N_COMPONENTS_GRID, PRIMARY_METRIC; print(TARGET_COLUMN, SMILES_COLUMN, CV_N_SPLITS, CV_N_REPEATS, N_COMPONENTS_GRID, PRIMARY_METRIC)"'

run_test "CV config equals 4x2" \
  'python -c "from src.config.experiment_config import CV_N_SPLITS, CV_N_REPEATS; assert CV_N_SPLITS == 4, CV_N_SPLITS; assert CV_N_REPEATS == 2, CV_N_REPEATS; print(\"cv_ok=\", CV_N_SPLITS, CV_N_REPEATS)"'

run_test "Dimensionality grid is valid" \
  'python -c "from src.config.experiment_config import N_COMPONENTS_GRID; assert N_COMPONENTS_GRID == [2,4,8,16,32,64,128], N_COMPONENTS_GRID; print(\"grid_ok=\", N_COMPONENTS_GRID)"'

pass "All config smoke tests completed"


