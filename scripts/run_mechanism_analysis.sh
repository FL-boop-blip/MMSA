#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
METHOD="${METHOD:-up_admm_lite}"
DATASET="${DATASET:-mosi}"
SEED="${SEED:-1111}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/fed_runs/mechanism_analysis}"

CONFIG_PATH="experiments/fed_configs/main_results/${METHOD}.yaml"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[mechanism] missing config: ${CONFIG_PATH}" >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

"${PYTHON_BIN}" experiments/run_experiment.py \
  --config "${CONFIG_PATH}" \
  --baseline "${METHOD}" \
  --output-root "${OUTPUT_ROOT}" \
  --set "experiment.dataset_name=${DATASET}" \
  --set "experiment.seed=${SEED}" \
  --set "analysis.enabled=true" \
  --set "analysis.confidence_eval_split=test" \
  --set "analysis.max_confidence_samples_per_client=128" \
  --set "analysis.reliability_split_quantile=0.5" \
  "$@"
