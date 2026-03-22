#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="$(pwd):$(pwd)/src:${PYTHONPATH:-}"

"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/local_only_mmsa.yaml --baseline local_only
"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/fedavg_mmsa.yaml --baseline fedavg
"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/fedprox_mmsa.yaml --baseline fedprox
"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/ditto_mmsa.yaml --baseline ditto
"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/reliability_weighted_fedavg_mmsa.yaml --baseline reliability_weighted_fedavg
"${PYTHON_BIN}" experiments/run_experiment.py --config experiments/fed_configs/up_admm_lite_mmsa.yaml --baseline up_admm_lite
