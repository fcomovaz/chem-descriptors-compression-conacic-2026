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

warn "This script creates smoke-test artifacts under outputs/runs and may update outputs/metrics/experiment_registry.csv."

run_test "Import utils package" \
  'python -c "from src.utils import set_seeds; print(\"utils import ok\")"'

run_test "Set reproducibility seeds" \
  'python -c "from src.utils import set_seeds; set_seeds(42); print(\"seed ok\")"'

run_test "Timer works" \
  'python -c "from src.utils import Timer; import time; t=Timer(); t.start(); time.sleep(0.01); elapsed=t.stop(); print(\"elapsed=\", elapsed); assert elapsed >= 0"'

run_test "Run directory and JSON IO work" \
  'python -c "from src.utils import create_run_id, init_run_dir, save_json, load_json; rid=create_run_id(\"smoke_test\"); rdir=init_run_dir(rid); p=rdir/\"test.json\"; save_json({\"ok\": True, \"run_id\": rid}, p); obj=load_json(p); print(obj); assert obj[\"ok\"] is True"'

run_test "Logger can write to a run log" \
  'python -c "from src.utils import setup_logger, create_run_id, init_run_dir; rid=create_run_id(\"logger_smoke\"); rdir=init_run_dir(rid); logger=setup_logger(\"smoke_logger\", log_file=rdir/\"run.log\"); logger.info(\"smoke log message\"); assert (rdir/\"run.log\").exists(); print(rdir/\"run.log\")"'

run_test "Registry can register a run" \
  'python -c "from src.utils import create_run_id, init_run_dir, register_run; rid=create_run_id(\"registry_smoke\"); rdir=init_run_dir(rid); metrics={\"rmse\": 0.0, \"mae\": 0.0, \"r2\": 1.0}; register_run(run_id=rid, method_name=\"smoke\", metrics=metrics, metadata={\"status\": \"completed\"}); print(\"registered=\", rid)"'

pass "==========All utility smoke tests completed=========="