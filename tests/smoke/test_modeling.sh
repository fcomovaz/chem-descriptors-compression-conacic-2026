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
  echo ""
}

info "Project root: $PROJECT_ROOT"

run_test "Import modeling modules" \
  'python -c "from src.modeling import evaluate_regression, create_xgboost_regressor, train_predict_evaluate; print(\"modeling import ok\")"'

run_test "Evaluate regression metrics" \
  'python -c "from src.modeling.evaluation import evaluate_regression; m=evaluate_regression([1,2,3], [1.1,1.9,3.2]); print(m); assert \"rmse\" in m; assert \"mae\" in m; assert \"r2\" in m"'

run_test "Check xgboost installation" \
  'python -c "import xgboost; print(\"xgboost_version=\", xgboost.__version__)"'

run_test "Synthetic XGBoost training" \
  'python -c "import numpy as np; from src.modeling.xgboost_train import train_predict_evaluate; X=np.random.rand(50,5); y=np.random.rand(50); model,predictions,metrics,timings=train_predict_evaluate(X[:40], y[:40], X[40:], y[40:]); print(\"predictions_shape=\", predictions.shape); print(\"metrics=\", metrics); print(\"timings=\", timings); assert \"rmse\" in metrics; assert \"mae\" in metrics; assert \"r2\" in metrics; assert \"fit_time\" in timings; assert \"predict_time\" in timings; assert \"total_time\" in timings"'

if [[ "${RUN_REAL_MODEL_TEST:-0}" == "1" ]]; then
  run_test "Real first-fold XGBoost smoke test" \
	'python -c "from src.data.load_data import load_raw_data; from src.data.select_endpoint import select_default_endpoint_dataset; from src.data.split_data import iter_repeated_kfold_splits, get_train_test_from_indices; from src.data.preprocessing import preprocess_and_validate_train_test_split; from src.modeling.xgboost_train import train_predict_evaluate; d,e=load_raw_data(); X,y=select_default_endpoint_dataset(d,e); r,f,tr,te=next(iter_repeated_kfold_splits(X,y)); Xtr,Xte,ytr,yte=get_train_test_from_indices(X,y,tr,te); Xtrp,Xtep,art=preprocess_and_validate_train_test_split(Xtr,Xte); model,predictions,metrics,timings=train_predict_evaluate(Xtrp,ytr,Xtep,yte); print(\"metrics=\", metrics); print(\"timings=\", timings); assert \"rmse\" in metrics; assert \"mae\" in metrics; assert \"r2\" in metrics"'
else
  warn "Skipping real first-fold model test. Run with RUN_REAL_MODEL_TEST=1 to enable."
fi


pass "All modeling smoke tests completed"


