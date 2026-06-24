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

run_test_multiline() {
  local name="$1"
  echo -e "\n${BLUE}==>${NC} $name"
  if python; then
    pass "$name"
  else
    fail "$name"
  fi
}

info "Project root: $PROJECT_ROOT"

# ---------------------------------------------------------------------------
# Python packages
# ---------------------------------------------------------------------------

run_test "Import numpy" \
  'python -c "import numpy; print(numpy.__version__)"'

run_test "Import pandas" \
  'python -c "import pandas; print(pandas.__version__)"'

run_test "Import matplotlib" \
  'python -c "import matplotlib; print(matplotlib.__version__)"'

run_test "Import seaborn" \
  'python -c "import seaborn; print(seaborn.__version__)"'

run_test "Import scikit-learn (sklearn)" \
  'python -c "import sklearn; from sklearn.impute import SimpleImputer; from sklearn.preprocessing import StandardScaler; from sklearn.decomposition import PCA; from sklearn.manifold import TSNE; print(sklearn.__version__)"'

# ---------------------------------------------------------------------------
# Data files exist (use heredocs to avoid quoting issues)
# ---------------------------------------------------------------------------

echo -e "\n${BLUE}==>${NC} summary_metrics_long.csv exists"
python << 'PYEOF'
from pathlib import Path
p = Path("outputs/metrics/summary_metrics_long.csv")
assert p.exists(), f"Missing: {p}"
print(f"size={p.stat().st_size} bytes")
PYEOF
if [ $? -eq 0 ]; then pass "summary_metrics_long.csv exists"; else fail "summary_metrics_long.csv exists"; fi

echo -e "\n${BLUE}==>${NC} tolerance_analysis.csv exists"
python << 'PYEOF'
from pathlib import Path
p = Path("outputs/metrics/tolerance_analysis.csv")
assert p.exists(), f"Missing: {p}"
print(f"size={p.stat().st_size} bytes")
PYEOF
if [ $? -eq 0 ]; then pass "tolerance_analysis.csv exists"; else fail "tolerance_analysis.csv exists"; fi

echo -e "\n${BLUE}==>${NC} molecules_descriptors.csv exists"
python << 'PYEOF'
from pathlib import Path
p = Path("data/raw/molecules_descriptors.csv")
assert p.exists(), f"Missing: {p}"
print(f"size={p.stat().st_size} bytes")
PYEOF
if [ $? -eq 0 ]; then pass "molecules_descriptors.csv exists"; else fail "molecules_descriptors.csv exists"; fi

echo -e "\n${BLUE}==>${NC} molecules_endpoints.csv exists"
python << 'PYEOF'
from pathlib import Path
p = Path("data/raw/molecules_endpoints.csv")
assert p.exists(), f"Missing: {p}"
print(f"size={p.stat().st_size} bytes")
PYEOF
if [ $? -eq 0 ]; then pass "molecules_endpoints.csv exists"; else fail "molecules_endpoints.csv exists"; fi

# ---------------------------------------------------------------------------
# Data content validation
# ---------------------------------------------------------------------------

echo -e "\n${BLUE}==>${NC} summary_metrics_long.csv structure"
python << 'PYEOF'
import pandas as pd
df = pd.read_csv("outputs/metrics/summary_metrics_long.csv")
print(f"rows={len(df)} cols={len(df.columns)}")
required = ["method", "target_column", "n_components", "rmse_mean", "mae_mean", "r2_mean"]
missing = [c for c in required if c not in df.columns]
assert not missing, f"Missing columns: {missing}"
methods = sorted(df["method"].unique())
print(f"methods={methods}")
endpoints = sorted(df["target_column"].unique())
print(f"endpoints={endpoints}")
comp = df[df["method"] != "original"]
comp_n = comp[comp["n_components"].notna()]
print(f"compressed_rows_with_n_components={len(comp_n)}")
assert len(comp_n) > 0, "No compressed rows with n_components"
PYEOF
if [ $? -eq 0 ]; then pass "summary_metrics_long.csv structure"; else fail "summary_metrics_long.csv structure"; fi

echo -e "\n${BLUE}==>${NC} tolerance_analysis.csv structure"
python << 'PYEOF'
import pandas as pd
tol = pd.read_csv("outputs/metrics/tolerance_analysis.csv")
print(f"rows={len(tol)}")
assert "acceptable_strict" in tol.columns, "Missing acceptable_strict column"
n_strict = int(tol["acceptable_strict"].sum())
print(f"strict_acceptable_count={n_strict}")
assert "rmse_increase_pct" in tol.columns, "Missing rmse_increase_pct"
assert "r2_retained_pct" in tol.columns, "Missing r2_retained_pct"
assert "mae_increase_pct" in tol.columns, "Missing mae_increase_pct"
PYEOF
if [ $? -eq 0 ]; then pass "tolerance_analysis.csv structure"; else fail "tolerance_analysis.csv structure"; fi

# ---------------------------------------------------------------------------
# Output folders ready
# ---------------------------------------------------------------------------

echo -e "\n${BLUE}==>${NC} Output folders exist"
python << 'PYEOF'
from pathlib import Path
folders = [
    Path("outputs/figures/paper/png"),
    Path("outputs/figures/paper/svg"),
    Path("outputs/figures/paper/pdf"),
    Path("outputs/reports"),
]
for f in folders:
    assert f.exists(), f"Missing: {f}"
    print(f"  {f} OK")
print("All output folders ready")
PYEOF
if [ $? -eq 0 ]; then pass "Output folders exist"; else fail "Output folders exist"; fi

# ---------------------------------------------------------------------------
# Figure modules syntax check
# ---------------------------------------------------------------------------

echo -e "\n${BLUE}==>${NC} Visualization modules syntax check"
python << 'PYEOF'
import py_compile, sys
modules = [
    "src/visualization/style.py",
    "src/visualization/data_loader.py",
    "src/visualization/plot_pipeline.py",
    "src/visualization/plot_baseline.py",
    "src/visualization/plot_best_methods.py",
    "src/visualization/plot_compression_performance.py",
    "src/visualization/plot_method_summary.py",
    "src/visualization/plot_runtime_comparison.py",
    "src/visualization/plot_acceptability.py",
    "src/visualization/plot_embeddings.py",
    "src/visualization/plot_explained_variance.py",
    "src/visualization/plot_ae_reconstruction.py",
    "src/visualization/plot_ranking.py",
    "src/visualization/plot_pareto.py",
    "src/visualization/plot_summary_panel.py",
    "src/visualization/generate_reports.py",
    "src/visualization/run_all.py",
]
for mod in modules:
    try:
        py_compile.compile(mod, doraise=True)
        print(f"  OK   {mod}")
    except py_compile.PyCompileError as e:
        print(f"  FAIL {mod}: {e}")
        sys.exit(1)
print("All modules syntax OK")
PYEOF
if [ $? -eq 0 ]; then pass "Visualization modules syntax check"; else fail "Visualization modules syntax check"; fi

pass "All figure dependency tests completed"
