#!/usr/bin/env bash
set -euo pipefail

# Aggregate key-ablation runs into CSV/JSON/LaTeX table drafts.
#
# Usage examples:
#   bash scripts/aggregate_ablations.sh
#   INPUT_CSV=results/fed_runs/ablations/r1/summary_rows.csv OUTPUT_DIR=results/fed_runs/ablations/r1/tables bash scripts/aggregate_ablations.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

INPUT_CSV="${INPUT_CSV:-results/fed_runs/ablations/summary_rows.csv}"
INPUT_ROOT="${INPUT_ROOT:-results/fed_runs/ablations}"
OUTPUT_DIR="${OUTPUT_DIR:-results/fed_runs/ablations/tables}"

mkdir -p "${OUTPUT_DIR}"

"${PYTHON_BIN}" experiments/aggregate_ablations.py \
  --input-csv "${INPUT_CSV}" \
  --input-root "${INPUT_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  "$@"
