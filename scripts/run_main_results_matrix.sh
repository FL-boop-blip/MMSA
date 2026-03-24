#!/usr/bin/env bash
set -euo pipefail

# Main-results matrix runner:
#   6 methods x 2 datasets x 3 partition protocols x N seeds.
#
# Usage examples:
#   bash scripts/run_main_results_matrix.sh
#   SEEDS="1111 1112" DATASETS="mosi" bash scripts/run_main_results_matrix.sh
#   OUTPUT_ROOT=results/fed_runs/main_results/r1 bash scripts/run_main_results_matrix.sh --set federated.num_rounds=20

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

METHODS_STR="${METHODS:-local_only fedavg fedprox ditto reliability_weighted_fedavg up_admm_lite}"
DATASETS_STR="${DATASETS:-mosi mosei}"
PARTITIONS_STR="${PARTITIONS:-iid label_skew modality_skew}"
SEEDS_STR="${SEEDS:-1111 1112 1113}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/fed_runs/main_results}"
SUMMARY_CSV="${SUMMARY_CSV:-${OUTPUT_ROOT}/summary_rows.csv}"
DRY_RUN="${DRY_RUN:-0}"
PRECHECK_DATA="${PRECHECK_DATA:-1}"
PRECHECK_MODEL_NAME="${PRECHECK_MODEL_NAME:-lf_dnn}"

read -r -a METHODS <<< "${METHODS_STR}"
read -r -a DATASETS <<< "${DATASETS_STR}"
read -r -a PARTITIONS <<< "${PARTITIONS_STR}"
read -r -a SEEDS <<< "${SEEDS_STR}"

EXTRA_ARGS=("$@")

if [[ "${PRECHECK_DATA}" == "1" ]]; then
  echo "[main-results] precheck datasets: ${DATASETS[*]}"
  "${PYTHON_BIN}" experiments/check_dataset_integrity.py \
    --model-name "${PRECHECK_MODEL_NAME}" \
    --datasets "${DATASETS[@]}"
fi

mkdir -p "${OUTPUT_ROOT}"

TOTAL=0
for method in "${METHODS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for partition in "${PARTITIONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        TOTAL=$((TOTAL + 1))
      done
    done
  done
done

echo "[main-results] output_root=${OUTPUT_ROOT}"
echo "[main-results] summary_csv=${SUMMARY_CSV}"
echo "[main-results] total_runs=${TOTAL}"

IDX=0
for method in "${METHODS[@]}"; do
  config_path="experiments/fed_configs/main_results/${method}.yaml"
  if [[ ! -f "${config_path}" ]]; then
    echo "[main-results] missing config: ${config_path}" >&2
    exit 1
  fi

  for dataset in "${DATASETS[@]}"; do
    for partition in "${PARTITIONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        IDX=$((IDX + 1))

        cmd=(
          "${PYTHON_BIN}" experiments/run_experiment.py
          --config "${config_path}"
          --baseline "${method}"
          --output-root "${OUTPUT_ROOT}"
          --set "runtime.summary_csv_path=${SUMMARY_CSV}"
          --set "experiment.dataset_name=${dataset}"
          --set "federated.partition_mode=${partition}"
          --set "experiment.seed=${seed}"
        )
        cmd+=("${EXTRA_ARGS[@]}")

        echo "[${IDX}/${TOTAL}] method=${method} dataset=${dataset} partition=${partition} seed=${seed}"
        if [[ "${DRY_RUN}" == "1" ]]; then
          printf '  DRY_RUN: '
          printf '%q ' "${cmd[@]}"
          printf '\n'
        else
          "${cmd[@]}"
        fi
      done
    done
  done
done

echo "[main-results] done"
echo "[main-results] aggregate with: bash scripts/aggregate_main_results.sh"
