#!/usr/bin/env bash
set -u

# Smoke tests for src/dimensionality_reduction/base.py.
# Run after the agent implements DR base utilities.
# Can be executed from anywhere inside the project repository.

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

run_test "Import DR base helpers" \
  'python -c "from src.dimensionality_reduction.base import validate_n_components, get_compression_ratio, get_compression_percentage, build_representation_name, embedding_to_dataframe, validate_embedding_shape, build_dr_metadata; print(\"dr base imports ok\")"'

run_test "Validate n_components" \
  'python -c "from src.dimensionality_reduction.base import validate_n_components; validate_n_components(16, 214); print(\"valid n_components ok\")"'

run_test "Reject invalid n_components" \
  "python - <<'PY'
from src.dimensionality_reduction.base import validate_n_components

try:
	validate_n_components(300, 214)
except ValueError as exc:
	print('caught expected ValueError:', exc)
else:
	raise Assertion('n_components > n_features')
PY"

run_test "Compression ratio and percentage" \
  'python -c "from src.dimensionality_reduction.base import get_compression_ratio, get_compression_percentage; ratio=get_compression_ratio(16,214); pct=get_compression_percentage(16,214); print(\"ratio=\", ratio); print(\"percentage=\", pct); assert abs(ratio - (16/214)) < 1e-12; assert abs(pct - (100*16/214)) < 1e-12"'

run_test "Representation naming" \
  'python -c "from src.dimensionality_reduction.base import build_representation_name; assert build_representation_name(\"original\") == \"original\"; assert build_representation_name(\"pca\", 16) == \"pca_16\"; assert build_representation_name(\"Transformer-AE\", 8) == \"transformer_ae_8\"; print(\"names ok\")"'

run_test "Embedding to DataFrame" \
  'python -c "import numpy as np; from src.dimensionality_reduction.base import embedding_to_dataframe; emb=np.random.rand(5,3); df=embedding_to_dataframe(emb, prefix=\"pca\"); print(df.shape); print(df.columns.tolist()); assert df.shape == (5,3); assert df.columns.tolist() == [\"pca_001\", \"pca_002\", \"pca_003\"]"'

run_test "Validate embedding shape" \
  'python -c "import numpy as np; from src.dimensionality_reduction.base import validate_embedding_shape; emb=np.random.rand(5,3); validate_embedding_shape(emb, expected_rows=5, expected_components=3); print(\"embedding shape ok\")"'

run_test "Build DR metadata" \
  'python -c "from src.dimensionality_reduction.base import build_dr_metadata; meta=build_dr_metadata(\"pca\", 16, 214, extra_metadata={\"fold\": 0}); print(meta); assert meta[\"method\"] == \"pca\"; assert meta[\"n_components\"] == 16; assert meta[\"original_dim\"] == 214; assert \"compression_ratio\" in meta; assert \"compression_percentage\" in meta; assert meta[\"fold\"] == 0"'

run_test "Import DR package exports" \
  'python -c "from src.dimensionality_reduction import get_compression_ratio, build_representation_name; print(get_compression_ratio(8,214)); print(build_representation_name(\"umap\", 8)); print(\"dr package exports ok\")"'

pass "All dimensionality reduction base smoke tests completed"


