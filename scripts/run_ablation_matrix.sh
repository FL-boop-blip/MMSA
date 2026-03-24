#!/usr/bin/env bash
set -euo pipefail

# Key ablation runner for UP-ADMM-lite.
#
# Ablations:
#   A: full model
#   B: remove uncertainty head
#   C: fixed rho (remove adaptive reliability-aware rho)
#   D: remove personalized head
#   E: replace ADMM with reliability-weighted FedAvg
#   F: confidence-only reliability
#
# Usage examples:
#   bash scripts/run_ablation_matrix.sh
#   DATASETS="mosi" PARTITIONS="iid label_skew" SEEDS="1111 1112" bash scripts/run_ablation_matrix.sh
#   OUTPUT_ROOT=results/fed_runs/ablations/r1 bash scripts/run_ablation_matrix.sh --set federated.num_rounds=20

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

CONFIG_PATH="${CONFIG_PATH:-experiments/fed_configs/ablations/up_admm_lite_ablations.yaml}"
ABLATIONS_STR="${ABLATIONS:-A B C D E F}"
DATASETS_STR="${DATASETS:-mosi}"
PARTITIONS_STR="${PARTITIONS:-iid label_skew modality_skew}"
SEEDS_STR="${SEEDS:-1111 1112 1113}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/fed_runs/ablations}"
SUMMARY_CSV="${SUMMARY_CSV:-${OUTPUT_ROOT}/summary_rows.csv}"
DRY_RUN="${DRY_RUN:-0}"
PRECHECK_DATA="${PRECHECK_DATA:-1}"
PRECHECK_MODEL_NAME="${PRECHECK_MODEL_NAME:-up_admm_lite}"

read -r -a ABLATIONS <<< "${ABLATIONS_STR}"
read -r -a DATASETS <<< "${DATASETS_STR}"
read -r -a PARTITIONS <<< "${PARTITIONS_STR}"
read -r -a SEEDS <<< "${SEEDS_STR}"

EXTRA_ARGS=("$@")

if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "[ablations] missing config: ${CONFIG_PATH}" >&2
  exit 1
fi

if [[ "${PRECHECK_DATA}" == "1" ]]; then
  echo "[ablations] precheck datasets: ${DATASETS[*]}"
  "${PYTHON_BIN}" experiments/check_dataset_integrity.py \
    --model-name "${PRECHECK_MODEL_NAME}" \
    --datasets "${DATASETS[@]}"
fi

ablation_desc() {
  case "$1" in
    A) echo "full_up_admm_lite" ;;
    B) echo "no_uncertainty_head" ;;
    C) echo "fixed_rho" ;;
    D) echo "no_personalized_head" ;;
    E) echo "rel_weighted_fedavg" ;;
    F) echo "confidence_only_reliability" ;;
    *) echo "custom_profile" ;;
  esac
}

mkdir -p "${OUTPUT_ROOT}"

TOTAL=0
for ab in "${ABLATIONS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    for partition in "${PARTITIONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        TOTAL=$((TOTAL + 1))
      done
    done
  done
done

echo "[ablations] output_root=${OUTPUT_ROOT}"
echo "[ablations] summary_csv=${SUMMARY_CSV}"
echo "[ablations] total_runs=${TOTAL}"

IDX=0
for ab in "${ABLATIONS[@]}"; do
  desc="$(ablation_desc "${ab}")"
  for dataset in "${DATASETS[@]}"; do
    for partition in "${PARTITIONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        IDX=$((IDX + 1))

        cmd=(
          "${PYTHON_BIN}" experiments/run_experiment.py
          --config "${CONFIG_PATH}"
          --output-root "${OUTPUT_ROOT}"
          --set "runtime.summary_csv_path=${SUMMARY_CSV}"
          --set "experiment.dataset_name=${dataset}"
          --set "federated.partition_mode=${partition}"
          --set "experiment.seed=${seed}"
          --set "ablation.enabled=true"
          --set "ablation.profile=${ab}"
          --set "ablation.tag=${ab}"
        )
        cmd+=("${EXTRA_ARGS[@]}")

        echo "[${IDX}/${TOTAL}] ablation=${ab}(${desc}) dataset=${dataset} partition=${partition} seed=${seed}"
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

echo "[ablations] done"
echo "[ablations] aggregate with: bash scripts/aggregate_ablations.sh"
