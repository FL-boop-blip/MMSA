#!/usr/bin/env bash
set -euo pipefail

# Parallel main-results runner (multi-GPU, single machine).
#
# Default behavior:
# - Use 6 GPUs: 0 1 2 3 4 5
# - Run matrix: 6 methods x 2 datasets x 3 partitions x 3 seeds
# - Each GPU owns one worker process; jobs are assigned round-robin to workers.
# - Each run writes an isolated partial CSV to avoid concurrent write collision.
# - After all jobs finish, partial CSVs are merged into OUTPUT_ROOT/summary_rows.csv.
#
# Examples:
#   bash scripts/run_main_results_matrix_parallel.sh
#   GPU_IDS="0 1 2 3 4 5" SEEDS="1111 1112" bash scripts/run_main_results_matrix_parallel.sh
#   DRY_RUN=1 METHODS="fedavg up_admm_lite" DATASETS="mosi" bash scripts/run_main_results_matrix_parallel.sh --set federated.num_rounds=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

METHODS_STR="${METHODS:-local_only fedavg fedprox ditto reliability_weighted_fedavg up_admm_lite}"
DATASETS_STR="${DATASETS:-mosi mosei}"
PARTITIONS_STR="${PARTITIONS:-iid label_skew modality_skew}"
SEEDS_STR="${SEEDS:-1111 1112 1113}"
GPU_IDS_STR="${GPU_IDS:-0 1 2 3 4 5}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/fed_runs/main_results_parallel}"
SUMMARY_ROWS_DIR="${SUMMARY_ROWS_DIR:-${OUTPUT_ROOT}/summary_rows_parts}"
MERGED_SUMMARY_CSV="${MERGED_SUMMARY_CSV:-${OUTPUT_ROOT}/summary_rows.csv}"
WORK_DIR="${WORK_DIR:-${OUTPUT_ROOT}/_parallel_jobs}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/logs_parallel}"

AUTO_AGGREGATE="${AUTO_AGGREGATE:-0}"
DRY_RUN="${DRY_RUN:-0}"
PRECHECK_DATA="${PRECHECK_DATA:-1}"
PRECHECK_MODEL_NAME="${PRECHECK_MODEL_NAME:-lf_dnn}"
LIVE_LOG="${LIVE_LOG:-0}"

read -r -a METHODS <<< "${METHODS_STR}"
read -r -a DATASETS <<< "${DATASETS_STR}"
read -r -a PARTITIONS <<< "${PARTITIONS_STR}"
read -r -a SEEDS <<< "${SEEDS_STR}"
read -r -a GPU_IDS <<< "${GPU_IDS_STR}"

EXTRA_ARGS=("$@")

if [[ "${PRECHECK_DATA}" == "1" ]]; then
  echo "[parallel-main-results] precheck datasets: ${DATASETS[*]}"
  "${PYTHON_BIN}" experiments/check_dataset_integrity.py \
    --model-name "${PRECHECK_MODEL_NAME}" \
    --datasets "${DATASETS[@]}"
fi

NUM_WORKERS=${#GPU_IDS[@]}
if [[ ${NUM_WORKERS} -le 0 ]]; then
  echo "[parallel-main-results] GPU_IDS is empty" >&2
  exit 1
fi

mkdir -p "${OUTPUT_ROOT}" "${SUMMARY_ROWS_DIR}" "${WORK_DIR}" "${LOG_DIR}"

# Prepare per-worker job files.
declare -a JOB_FILES=()
for ((w=0; w<NUM_WORKERS; w++)); do
  job_file="${WORK_DIR}/worker_${w}.tsv"
  : > "${job_file}"
  JOB_FILES+=("${job_file}")
done

TOTAL=0
JOB_IDX=0
for method in "${METHODS[@]}"; do
  config_path="experiments/fed_configs/main_results/${method}.yaml"
  if [[ ! -f "${config_path}" ]]; then
    echo "[parallel-main-results] missing config: ${config_path}" >&2
    exit 1
  fi

  for dataset in "${DATASETS[@]}"; do
    for partition in "${PARTITIONS[@]}"; do
      for seed in "${SEEDS[@]}"; do
        worker_idx=$((JOB_IDX % NUM_WORKERS))
        printf '%s\t%s\t%s\t%s\n' "${method}" "${dataset}" "${partition}" "${seed}" >> "${JOB_FILES[${worker_idx}]}"
        TOTAL=$((TOTAL + 1))
        JOB_IDX=$((JOB_IDX + 1))
      done
    done
  done
done

echo "[parallel-main-results] output_root=${OUTPUT_ROOT}"
echo "[parallel-main-results] gpu_ids=${GPU_IDS_STR}"
echo "[parallel-main-results] num_workers=${NUM_WORKERS}"
echo "[parallel-main-results] total_runs=${TOTAL}"

run_worker() {
  local worker_idx="$1"
  local gpu_id="$2"
  local job_file="$3"

  while IFS=$'\t' read -r method dataset partition seed || [[ -n "${method:-}" ]]; do
    [[ -z "${method:-}" ]] && continue

    local tag="${method}_${dataset}_${partition}_seed${seed}"
    local part_csv="${SUMMARY_ROWS_DIR}/row_${tag}.csv"
    local log_file="${LOG_DIR}/worker${worker_idx}_${tag}.log"

    local cmd=(
      env CUDA_VISIBLE_DEVICES="${gpu_id}"
      "${PYTHON_BIN}" experiments/run_experiment.py
      --config "experiments/fed_configs/main_results/${method}.yaml"
      --baseline "${method}"
      --output-root "${OUTPUT_ROOT}"
      --set "runtime.summary_csv_path=${part_csv}"
      --set "experiment.device=cuda:0"
      --set "experiment.dataset_name=${dataset}"
      --set "federated.partition_mode=${partition}"
      --set "experiment.seed=${seed}"
    )
    cmd+=("${EXTRA_ARGS[@]}")

    echo "[worker ${worker_idx}][gpu ${gpu_id}] ${tag}"
    if [[ "${DRY_RUN}" == "1" ]]; then
      printf '  DRY_RUN: '
      printf '%q ' "${cmd[@]}"
      printf '\n'
    else
      if [[ "${LIVE_LOG}" == "1" ]]; then
        "${cmd[@]}" 2>&1 | tee "${log_file}"
      else
        "${cmd[@]}" > "${log_file}" 2>&1
      fi
    fi
  done < "${job_file}"
}

# Launch one worker process per GPU.
declare -a PIDS=()
for ((w=0; w<NUM_WORKERS; w++)); do
  run_worker "${w}" "${GPU_IDS[${w}]}" "${JOB_FILES[${w}]}" &
  PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "${pid}"; then
    FAIL=1
  fi
done

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[parallel-main-results] DRY_RUN finished"
  exit 0
fi

if [[ ${FAIL} -ne 0 ]]; then
  echo "[parallel-main-results] at least one worker failed" >&2
  exit 1
fi

# Merge partial CSV files into one summary_rows.csv.
python - <<'PY' "${SUMMARY_ROWS_DIR}" "${MERGED_SUMMARY_CSV}"
import csv
import sys
from pathlib import Path

parts_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])

rows = []
for path in sorted(parts_dir.glob('*.csv')):
    try:
        with open(path, 'r', encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f)
            rows.extend(list(reader))
    except Exception:
        continue

if not rows:
    print(f"[parallel-main-results] no partial rows found in {parts_dir}")
    sys.exit(0)

fieldnames = list(rows[0].keys())
out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, 'w', encoding='utf-8', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow(row)

print(f"[parallel-main-results] merged_rows={len(rows)} -> {out_path}")
PY

if [[ "${AUTO_AGGREGATE}" == "1" ]]; then
  INPUT_CSV="${MERGED_SUMMARY_CSV}" INPUT_ROOT="${OUTPUT_ROOT}" OUTPUT_DIR="${OUTPUT_ROOT}/tables" \
    bash scripts/aggregate_main_results.sh
fi

echo "[parallel-main-results] done"
echo "[parallel-main-results] merged summary: ${MERGED_SUMMARY_CSV}"
