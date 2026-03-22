#!/usr/bin/env bash
set -euo pipefail

CONFIG_PATH="${1:-experiments/fed_configs/fedavg_mmsa_minimal.yaml}"
if [ $# -gt 0 ]; then
  shift
fi

PYTHON_BIN="${PYTHON_BIN:-python}"

# Include repo root for local modules under federated/, models_fed/, trainers_fed/.
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

# Keep execution standalone and avoid touching original MMSA single-machine entrypoints.
"${PYTHON_BIN}" experiments/run_fedavg_mmsa.py --config "${CONFIG_PATH}" "$@"
