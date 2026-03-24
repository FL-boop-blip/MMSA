#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/src:${PYTHONPATH:-}"

PHASE="${PHASE:-all}"                           # all | phase1 | phase2 | phase3 | phase4 | phase5 | phase6
FAST_CHECK="${FAST_CHECK:-1}"                   # 1: run minimal checkpoint before full matrix
FAST_CHECK_ONLY="${FAST_CHECK_ONLY:-0}"         # 1: stop after minimal checkpoint
FORCE_CONTINUE="${FORCE_CONTINUE:-0}"           # 1: ignore gate failures
ENABLE_PARALLEL_MAIN="${ENABLE_PARALLEL_MAIN:-0}" # 1: phase1 full uses multi-GPU parallel runner

RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)}"
BASE_ROOT="${BASE_ROOT:-results/fed_runs/phased/${RUN_TAG}}"

# ---------- Phase 1 (Main Results) ----------
FAST_MAIN_METHODS="${FAST_MAIN_METHODS:-fedavg reliability_weighted_fedavg up_admm_lite}"
FAST_MAIN_DATASETS="${FAST_MAIN_DATASETS:-mosi}"
FAST_MAIN_PARTITIONS="${FAST_MAIN_PARTITIONS:-iid}"
FAST_MAIN_SEEDS="${FAST_MAIN_SEEDS:-1111}"
FAST_MAIN_ROUNDS="${FAST_MAIN_ROUNDS:-10}"

MAIN_METHODS="${MAIN_METHODS:-local_only fedavg fedprox ditto reliability_weighted_fedavg up_admm_lite}"
MAIN_DATASETS="${MAIN_DATASETS:-mosi mosei}"
MAIN_PARTITIONS="${MAIN_PARTITIONS:-iid label_skew modality_skew}"
MAIN_SEEDS="${MAIN_SEEDS:-1111 1112 1113}"
GPU_IDS="${GPU_IDS:-0}"

# Gate: lower is better (MAE), require up_admm_lite no worse than fedavg by this margin.
PHASE1_MIN_IMPROVEMENT="${PHASE1_MIN_IMPROVEMENT:-0.0}"

# ---------- Phase 2 (Ablation) ----------
FAST_ABLATIONS="${FAST_ABLATIONS:-A C E}"
FAST_ABLATION_DATASETS="${FAST_ABLATION_DATASETS:-mosi}"
FAST_ABLATION_PARTITIONS="${FAST_ABLATION_PARTITIONS:-iid}"
FAST_ABLATION_SEEDS="${FAST_ABLATION_SEEDS:-1111}"
FAST_ABLATION_ROUNDS="${FAST_ABLATION_ROUNDS:-10}"

ABLATIONS="${ABLATIONS:-A B C D E F}"
ABLATION_DATASETS="${ABLATION_DATASETS:-mosi}"
ABLATION_PARTITIONS="${ABLATION_PARTITIONS:-iid label_skew modality_skew}"
ABLATION_SEEDS="${ABLATION_SEEDS:-1111 1112 1113}"

# Gate: A should not regress too much against E in quick ablation.
PHASE2_MAX_REGRESSION_VS_E="${PHASE2_MAX_REGRESSION_VS_E:-0.01}"

# ---------- Phase 3 (Robustness) ----------
FAST_ROBUST_SWEEPS="${FAST_ROBUST_SWEEPS:-missing_rate}"
FAST_ROBUST_METHODS="${FAST_ROBUST_METHODS:-fedavg,up_admm_lite}"
FAST_ROBUST_DATASETS="${FAST_ROBUST_DATASETS:-mosi}"
FAST_ROBUST_SEEDS="${FAST_ROBUST_SEEDS:-1111}"

ROBUST_SWEEPS="${ROBUST_SWEEPS:-missing_rate,noisy_client_ratio,label_skew_severity}"
ROBUST_METHODS="${ROBUST_METHODS:-fedavg,personalized_baseline,reliability_weighted_fedavg,up_admm_lite}"
ROBUST_DATASETS="${ROBUST_DATASETS:-mosi}"
ROBUST_SEEDS="${ROBUST_SEEDS:-1111,1112}"

# ---------- Phase 4 (Mechanism) ----------
FAST_MECH_METHODS="${FAST_MECH_METHODS:-up_admm_lite}"
MECH_METHODS="${MECH_METHODS:-up_admm_lite,reliability_weighted_fedavg}"
MECH_DATASET="${MECH_DATASET:-mosi}"
MECH_SEED="${MECH_SEED:-1111}"

# ---------- Phase 5 (Efficiency) ----------
EFF_METHODS="${EFF_METHODS:-fedavg,ditto,reliability_weighted_fedavg,up_admm_lite}"
EFF_COST_KEY="${EFF_COST_KEY:-total_train_time_sec}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

run_cmd() {
  log "CMD: $*"
  "$@"
}

require_file() {
  local path="$1"
  if [[ ! -f "$path" ]]; then
    echo "[error] required file not found: $path" >&2
    return 1
  fi
}

phase1_gate() {
  local csv_path="$1"
  local min_improve="$2"
  local gate_dataset="${GATE_DATASET:-mosi}"
  local gate_partition="${GATE_PARTITION:-iid}"

  "${PYTHON_BIN}" - "$csv_path" "$gate_dataset" "$gate_partition" "$min_improve" <<'PY'
import csv
import math
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
dataset = sys.argv[2].strip().lower()
partition = sys.argv[3].strip().lower()
min_improve = float(sys.argv[4])

if not csv_path.exists():
    print(f"[gate-phase1] missing csv: {csv_path}")
    sys.exit(2)

rows = []
with open(csv_path, 'r', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        if str(r.get('dataset', '')).strip().lower() != dataset:
            continue
        if str(r.get('partition_mode', '')).strip().lower() != partition:
            continue
        rows.append(r)

if not rows:
    print(f"[gate-phase1] no rows for dataset={dataset}, partition={partition}")
    sys.exit(2)

def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except Exception:
        return float('nan')

def mean_method(method):
    vals = [to_float(r.get('average_test_metric')) for r in rows if str(r.get('method_name', '')).strip().lower() == method]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return float('nan')
    return sum(vals) / len(vals)

fedavg = mean_method('fedavg')
up = mean_method('up_admm_lite')
if not (math.isfinite(fedavg) and math.isfinite(up)):
    print(f"[gate-phase1] missing fedavg/up_admm_lite rows in {csv_path}")
    sys.exit(2)

improve = fedavg - up  # lower is better
print(f"[gate-phase1] fedavg_mean={fedavg:.6f}, up_admm_lite_mean={up:.6f}, improve={improve:.6f}")
if improve + 1e-12 < min_improve:
    print(f"[gate-phase1] FAIL: improve {improve:.6f} < min_required {min_improve:.6f}")
    sys.exit(1)
print("[gate-phase1] PASS")
PY
}

phase2_gate() {
  local csv_path="$1"
  local max_reg="$2"

  "${PYTHON_BIN}" - "$csv_path" "$max_reg" <<'PY'
import csv
import math
import sys
from pathlib import Path

csv_path = Path(sys.argv[1])
max_reg = float(sys.argv[2])

if not csv_path.exists():
    print(f"[gate-phase2] missing csv: {csv_path}")
    sys.exit(2)

rows = []
with open(csv_path, 'r', encoding='utf-8', newline='') as f:
    for r in csv.DictReader(f):
        if str(r.get('ablation_profile', '')).strip().upper() in {'A', 'E'}:
            rows.append(r)

if not rows:
    print(f"[gate-phase2] no A/E rows in {csv_path}")
    sys.exit(2)

def to_float(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float('nan')
    except Exception:
        return float('nan')

def mean_ab(ab):
    vals = [to_float(r.get('average_test_metric')) for r in rows if str(r.get('ablation_profile', '')).strip().upper() == ab]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return float('nan')
    return sum(vals) / len(vals)

a = mean_ab('A')
e = mean_ab('E')
if not (math.isfinite(a) and math.isfinite(e)):
    print(f"[gate-phase2] missing A or E values in {csv_path}")
    sys.exit(2)

reg = a - e  # lower is better; >0 means A worse than E
print(f"[gate-phase2] A_mean={a:.6f}, E_mean={e:.6f}, A_minus_E={reg:.6f}")
if reg > max_reg:
    print(f"[gate-phase2] FAIL: regression {reg:.6f} > allowed {max_reg:.6f}")
    sys.exit(1)
print("[gate-phase2] PASS")
PY
}

phase1_main() {
  local phase_root="${BASE_ROOT}/phase1_main"
  local fast_root="${phase_root}/fastcheck"
  local full_root="${phase_root}/full"

  mkdir -p "${phase_root}"

  if [[ "${FAST_CHECK}" == "1" ]]; then
    log "Phase1 fast-check: minimal main-result matrix"
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      OUTPUT_ROOT="${fast_root}" \
      SUMMARY_CSV="${fast_root}/summary_rows.csv" \
      METHODS="${FAST_MAIN_METHODS}" \
      DATASETS="${FAST_MAIN_DATASETS}" \
      PARTITIONS="${FAST_MAIN_PARTITIONS}" \
      SEEDS="${FAST_MAIN_SEEDS}" \
      PRECHECK_DATA=1 \
      bash scripts/run_main_results_matrix.sh \
      --set "federated.num_rounds=${FAST_MAIN_ROUNDS}" \
      --set "runtime.save_checkpoints=false" \
      --set "runtime.save_personalized_checkpoints=false"

    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      INPUT_CSV="${fast_root}/summary_rows.csv" \
      INPUT_ROOT="${fast_root}" \
      OUTPUT_DIR="${fast_root}/tables" \
      AGGREGATE_EFFICIENCY=1 \
      EFF_OUTPUT_DIR="${fast_root}/tables/efficiency" \
      bash scripts/aggregate_main_results.sh

    if ! phase1_gate "${fast_root}/summary_rows.csv" "${PHASE1_MIN_IMPROVEMENT}"; then
      if [[ "${FORCE_CONTINUE}" != "1" ]]; then
        echo "[phase1] gate failed. Set FORCE_CONTINUE=1 to continue anyway." >&2
        exit 1
      fi
      log "Phase1 gate failed but FORCE_CONTINUE=1, continue"
    fi

    if [[ "${FAST_CHECK_ONLY}" == "1" ]]; then
      log "FAST_CHECK_ONLY=1, stop after phase1 fast-check"
      return
    fi
  fi

  log "Phase1 full: main-results matrix"
  if [[ "${ENABLE_PARALLEL_MAIN}" == "1" ]] && [[ "$(wc -w <<< "${GPU_IDS}")" -gt 1 ]]; then
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      OUTPUT_ROOT="${full_root}" \
      SUMMARY_ROWS_DIR="${full_root}/summary_rows_parts" \
      MERGED_SUMMARY_CSV="${full_root}/summary_rows.csv" \
      METHODS="${MAIN_METHODS}" \
      DATASETS="${MAIN_DATASETS}" \
      PARTITIONS="${MAIN_PARTITIONS}" \
      SEEDS="${MAIN_SEEDS}" \
      GPU_IDS="${GPU_IDS}" \
      PRECHECK_DATA=1 \
      AUTO_AGGREGATE=0 \
      bash scripts/run_main_results_matrix_parallel.sh
  else
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      OUTPUT_ROOT="${full_root}" \
      SUMMARY_CSV="${full_root}/summary_rows.csv" \
      METHODS="${MAIN_METHODS}" \
      DATASETS="${MAIN_DATASETS}" \
      PARTITIONS="${MAIN_PARTITIONS}" \
      SEEDS="${MAIN_SEEDS}" \
      PRECHECK_DATA=1 \
      bash scripts/run_main_results_matrix.sh
  fi

  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    INPUT_CSV="${full_root}/summary_rows.csv" \
    INPUT_ROOT="${full_root}" \
    OUTPUT_DIR="${full_root}/tables" \
    AGGREGATE_EFFICIENCY=1 \
    EFF_OUTPUT_DIR="${full_root}/tables/efficiency" \
    bash scripts/aggregate_main_results.sh
}

phase2_ablation() {
  local phase_root="${BASE_ROOT}/phase2_ablation"
  local fast_root="${phase_root}/fastcheck"
  local full_root="${phase_root}/full"

  mkdir -p "${phase_root}"

  if [[ "${FAST_CHECK}" == "1" ]]; then
    log "Phase2 fast-check: key ablations (A/C/E)"
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      OUTPUT_ROOT="${fast_root}" \
      SUMMARY_CSV="${fast_root}/summary_rows.csv" \
      ABLATIONS="${FAST_ABLATIONS}" \
      DATASETS="${FAST_ABLATION_DATASETS}" \
      PARTITIONS="${FAST_ABLATION_PARTITIONS}" \
      SEEDS="${FAST_ABLATION_SEEDS}" \
      PRECHECK_DATA=1 \
      bash scripts/run_ablation_matrix.sh \
      --set "federated.num_rounds=${FAST_ABLATION_ROUNDS}" \
      --set "runtime.save_checkpoints=false" \
      --set "runtime.save_personalized_checkpoints=false"

    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      INPUT_CSV="${fast_root}/summary_rows.csv" \
      INPUT_ROOT="${fast_root}" \
      OUTPUT_DIR="${fast_root}/tables" \
      bash scripts/aggregate_ablations.sh

    if ! phase2_gate "${fast_root}/summary_rows.csv" "${PHASE2_MAX_REGRESSION_VS_E}"; then
      if [[ "${FORCE_CONTINUE}" != "1" ]]; then
        echo "[phase2] gate failed. Set FORCE_CONTINUE=1 to continue anyway." >&2
        exit 1
      fi
      log "Phase2 gate failed but FORCE_CONTINUE=1, continue"
    fi

    if [[ "${FAST_CHECK_ONLY}" == "1" ]]; then
      log "FAST_CHECK_ONLY=1, stop after phase2 fast-check"
      return
    fi
  fi

  log "Phase2 full: ablation matrix"
  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    OUTPUT_ROOT="${full_root}" \
    SUMMARY_CSV="${full_root}/summary_rows.csv" \
    ABLATIONS="${ABLATIONS}" \
    DATASETS="${ABLATION_DATASETS}" \
    PARTITIONS="${ABLATION_PARTITIONS}" \
    SEEDS="${ABLATION_SEEDS}" \
    PRECHECK_DATA=1 \
    bash scripts/run_ablation_matrix.sh

  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    INPUT_CSV="${full_root}/summary_rows.csv" \
    INPUT_ROOT="${full_root}" \
    OUTPUT_DIR="${full_root}/tables" \
    bash scripts/aggregate_ablations.sh
}

phase3_robustness() {
  local phase_root="${BASE_ROOT}/phase3_robustness"
  mkdir -p "${phase_root}"

  if [[ "${FAST_CHECK}" == "1" ]]; then
    local fast_root="${phase_root}/fastcheck"
    log "Phase3 fast-check: one robustness sweep (missing_rate), 2 methods, 1 seed"
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      bash scripts/run_robustness_sweep.sh \
      --output-root "${fast_root}" \
      --only-sweeps "${FAST_ROBUST_SWEEPS}" \
      --only-methods "${FAST_ROBUST_METHODS}" \
      --datasets "${FAST_ROBUST_DATASETS}" \
      --seeds "${FAST_ROBUST_SEEDS}"

    if [[ "${FAST_CHECK_ONLY}" == "1" ]]; then
      log "FAST_CHECK_ONLY=1, stop after phase3 fast-check"
      return
    fi
  fi

  local full_root="${phase_root}/full"
  log "Phase3 full: robustness sweeps"
  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    bash scripts/run_robustness_sweep.sh \
    --output-root "${full_root}" \
    --only-sweeps "${ROBUST_SWEEPS}" \
    --only-methods "${ROBUST_METHODS}" \
    --datasets "${ROBUST_DATASETS}" \
    --seeds "${ROBUST_SEEDS}"
}

phase4_mechanism() {
  local phase_root="${BASE_ROOT}/phase4_mechanism"
  local run_root="${phase_root}/runs"
  mkdir -p "${run_root}"

  local method_csv="${MECH_METHODS}"
  if [[ "${FAST_CHECK}" == "1" ]]; then
    method_csv="${FAST_MECH_METHODS}"
  fi

  IFS=',' read -r -a methods <<< "${method_csv}"
  for method in "${methods[@]}"; do
    method="$(echo "${method}" | xargs)"
    [[ -z "${method}" ]] && continue

    log "Phase4 mechanism: method=${method}, dataset=${MECH_DATASET}, seed=${MECH_SEED}"
    run_cmd env \
      PYTHON_BIN="${PYTHON_BIN}" \
      METHOD="${method}" \
      DATASET="${MECH_DATASET}" \
      SEED="${MECH_SEED}" \
      OUTPUT_ROOT="${run_root}" \
      bash scripts/run_mechanism_analysis.sh

    local method_dir="${run_root}/${method}"
    local latest_run=""
    latest_run="$(find "${method_dir}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n1 || true)"
    if [[ -z "${latest_run}" ]]; then
      echo "[phase4] cannot find run dir under ${method_dir}" >&2
      if [[ "${FORCE_CONTINUE}" != "1" ]]; then
        exit 1
      fi
      continue
    fi

    run_cmd "${PYTHON_BIN}" analysis/mechanism/build_mechanism_csv.py --run-dir "${latest_run}"
    run_cmd "${PYTHON_BIN}" analysis/mechanism/plot_mechanism.py --analysis-dir "${latest_run}/analysis"
  done
}

phase5_efficiency() {
  local phase_root="${BASE_ROOT}/phase5_efficiency"
  mkdir -p "${phase_root}"

  local input_csv="${BASE_ROOT}/phase1_main/full/summary_rows.csv"
  local input_root="${BASE_ROOT}/phase1_main/full"
  if [[ ! -f "${input_csv}" ]]; then
    input_csv="${BASE_ROOT}/phase1_main/fastcheck/summary_rows.csv"
    input_root="${BASE_ROOT}/phase1_main/fastcheck"
  fi

  require_file "${input_csv}"

  run_cmd env \
    PYTHON_BIN="${PYTHON_BIN}" \
    INPUT_CSV="${input_csv}" \
    INPUT_ROOT="${input_root}" \
    OUTPUT_DIR="${phase_root}" \
    METHODS="${EFF_METHODS}" \
    COST_KEY="${EFF_COST_KEY}" \
    bash scripts/aggregate_efficiency.sh
}

phase6_export() {
  local phase_root="${BASE_ROOT}/phase6_export"
  mkdir -p "${phase_root}"

  run_cmd "${PYTHON_BIN}" export_paper_assets.py \
    --scan-roots "${BASE_ROOT}" \
    --output-dir "${phase_root}/paper_assets"
}

run_phase_by_name() {
  case "$1" in
    phase1) phase1_main ;;
    phase2) phase2_ablation ;;
    phase3) phase3_robustness ;;
    phase4) phase4_mechanism ;;
    phase5) phase5_efficiency ;;
    phase6) phase6_export ;;
    *)
      echo "Unknown phase: $1" >&2
      exit 1
      ;;
  esac
}

main() {
  log "BASE_ROOT=${BASE_ROOT}"
  log "PHASE=${PHASE}, FAST_CHECK=${FAST_CHECK}, FAST_CHECK_ONLY=${FAST_CHECK_ONLY}, ENABLE_PARALLEL_MAIN=${ENABLE_PARALLEL_MAIN}"

  case "${PHASE}" in
    all)
      run_phase_by_name phase1
      run_phase_by_name phase2
      run_phase_by_name phase3
      run_phase_by_name phase4
      run_phase_by_name phase5
      run_phase_by_name phase6
      ;;
    phase1|phase2|phase3|phase4|phase5|phase6)
      run_phase_by_name "${PHASE}"
      ;;
    *)
      echo "Unsupported PHASE=${PHASE}. Use all|phase1|phase2|phase3|phase4|phase5|phase6" >&2
      exit 1
      ;;
  esac

  log "Pipeline finished. Outputs under: ${BASE_ROOT}"
}

main "$@"
