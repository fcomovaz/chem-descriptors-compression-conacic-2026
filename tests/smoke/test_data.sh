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

run_test "Import data package" \
  'python -c "from src.data import load_raw_data, select_default_endpoint_dataset, iter_repeated_kfold_splits, preprocess_and_validate_train_test_split; print(\"src.data import ok\")"'

run_test "Load raw CSV files" \
  'python -c "from src.data.load_data import load_raw_data; d,e=load_raw_data(); print(\"descriptors_shape=\", d.shape); print(\"endpoints_shape=\", e.shape); assert len(d)>0; assert len(e)>0"'

run_test "Configured target column exists" \
  'python -c "from src.data.load_data import load_endpoints; from src.config.experiment_config import TARGET_COLUMN; e=load_endpoints(); print(\"target=\", TARGET_COLUMN); print(\"exists=\", TARGET_COLUMN in e.columns); assert TARGET_COLUMN in e.columns"'

run_test "Configured SMILES column exists where required" \
  'python -c "from src.data.load_data import load_raw_data; from src.config.experiment_config import SMILES_COLUMN; d,e=load_raw_data(); print(\"smiles=\", SMILES_COLUMN); print(\"in_descriptors=\", SMILES_COLUMN in d.columns); print(\"in_endpoints=\", SMILES_COLUMN in e.columns); assert SMILES_COLUMN in d.columns or SMILES_COLUMN in e.columns"'

run_test "Select endpoint dataset" \
  'python -c "from src.data.load_data import load_raw_data; from src.data.select_endpoint import select_default_endpoint_dataset; d,e=load_raw_data(); X,y=select_default_endpoint_dataset(d,e); print(\"X_shape=\", X.shape); print(\"y_shape=\", y.shape); print(\"y_missing=\", y.isna().sum()); assert len(X)==len(y); assert len(X)>0; assert y.isna().sum()==0"'

run_test "RepeatedKFold produces 8 splits" \
  'python -c "from src.data.load_data import load_raw_data; from src.data.select_endpoint import select_default_endpoint_dataset; from src.data.split_data import iter_repeated_kfold_splits; d,e=load_raw_data(); X,y=select_default_endpoint_dataset(d,e); splits=list(iter_repeated_kfold_splits(X,y)); print(\"num_splits=\", len(splits)); print(\"first_split_train_test=\", len(splits[0][2]), len(splits[0][3])); assert len(splits)==8"'

run_test "Preprocess first fold without leakage" \
  'python -c "from src.data.load_data import load_raw_data; from src.data.select_endpoint import select_default_endpoint_dataset; from src.data.split_data import iter_repeated_kfold_splits, get_train_test_from_indices; from src.data.preprocessing import preprocess_and_validate_train_test_split; d,e=load_raw_data(); X,y=select_default_endpoint_dataset(d,e); r,f,tr,te=next(iter_repeated_kfold_splits(X,y)); Xtr,Xte,ytr,yte=get_train_test_from_indices(X,y,tr,te); Xtrp,Xtep,art=preprocess_and_validate_train_test_split(Xtr,Xte); print(\"processed_train=\", Xtrp.shape); print(\"processed_test=\", Xtep.shape); print(\"removed_zero_variance=\", len(art.removed_zero_variance_columns)); print(\"selected_features=\", len(art.selected_feature_columns)); assert Xtrp.shape[1] == Xtep.shape[1]; assert Xtrp.shape[0] == len(ytr); assert Xtep.shape[0] == len(yte)"'

pass "All data smoke tests completed"


