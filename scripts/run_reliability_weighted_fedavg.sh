#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-experiments/fed_configs/reliability_weighted_fedavg_mmsa.yaml}"
if [ $# -gt 0 ]; then
  shift
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$(pwd):$(pwd)/src:${PYTHONPATH:-}"

"${PYTHON_BIN}" experiments/run_experiment.py --config "${CONFIG_PATH}" "$@"
