#!/usr/bin/env bash
set -euo pipefail

# Aggregate multi-seed main-results rows into mean +- std tables.
#
# Usage examples:
#   bash scripts/aggregate_main_results.sh
#   INPUT_CSV=results/fed_runs/main_results/r1/summary_rows.csv OUTPUT_DIR=results/fed_runs/main_results/r1/tables bash scripts/aggregate_main_results.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

INPUT_CSV="${INPUT_CSV:-results/fed_runs/main_results/summary_rows.csv}"
INPUT_ROOT="${INPUT_ROOT:-results/fed_runs/main_results}"
OUTPUT_DIR="${OUTPUT_DIR:-results/fed_runs/main_results/tables}"

mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" experiments/aggregate_main_results.py \
  --input-csv "${INPUT_CSV}" \
  --input-root "${INPUT_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"

if [[ "${AGGREGATE_EFFICIENCY:-1}" == "1" ]]; then
  EFF_OUTPUT_DIR="${EFF_OUTPUT_DIR:-${OUTPUT_DIR}/efficiency}" \
  INPUT_CSV="${INPUT_CSV}" INPUT_ROOT="${INPUT_ROOT}" OUTPUT_DIR="${EFF_OUTPUT_DIR}" \
    bash scripts/aggregate_efficiency.sh
fi
