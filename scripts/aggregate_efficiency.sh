#!/usr/bin/env bash
set -euo pipefail

# Aggregate efficiency/resource metrics and render performance-cost tradeoff plots.
#
# Usage examples:
#   bash scripts/aggregate_efficiency.sh
#   INPUT_CSV=results/fed_runs/main_results/r1/summary_rows.csv OUTPUT_DIR=results/fed_runs/main_results/r1/efficiency bash scripts/aggregate_efficiency.sh
#   COST_KEY=avg_round_communication_params bash scripts/aggregate_efficiency.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

INPUT_CSV="${INPUT_CSV:-results/fed_runs/main_results/summary_rows.csv}"
INPUT_ROOT="${INPUT_ROOT:-results/fed_runs/main_results}"
OUTPUT_DIR="${OUTPUT_DIR:-results/fed_runs/main_results/efficiency}"
METHODS="${METHODS:-fedavg,ditto,reliability_weighted_fedavg,up_admm_lite}"
COST_KEY="${COST_KEY:-total_train_time_sec}"
SKIP_PLOT="${SKIP_PLOT:-0}"

mkdir -p "${OUTPUT_DIR}"

CMD=(
  "${PYTHON_BIN}" experiments/aggregate_efficiency.py
  --input-csv "${INPUT_CSV}"
  --input-root "${INPUT_ROOT}"
  --output-dir "${OUTPUT_DIR}"
  --methods "${METHODS}"
  --cost-key "${COST_KEY}"
)

if [[ "${SKIP_PLOT}" == "1" ]]; then
  CMD+=(--skip-plot)
fi

"${CMD[@]}" "$@"
