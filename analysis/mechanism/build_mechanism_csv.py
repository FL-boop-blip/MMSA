#!/usr/bin/env python3
"""Offline builder for mechanism-analysis CSV files.

Input:
- one run directory from experiments/run_experiment.py
  - metrics/summary.json
  - metrics/history.json
  - optional analysis/confidence_error_samples.csv

Output (under analysis dir):
- reliability_vs_quality.csv
- rho_evolution.csv
- rho_distribution_by_round.csv
- admm_residuals.csv
- reliability_group_performance.csv
- reliability_group_clients.csv
- mechanism_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_DIR = REPO_ROOT / "experiments"
if str(EXPERIMENTS_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS_DIR))

from mechanism_analysis import (  # noqa: E402
    build_admm_residual_rows,
    build_reliability_group_rows,
    build_reliability_quality_rows,
    build_rho_distribution_rows,
    build_rho_evolution_rows,
    compute_correlation,
    dump_json,
    extract_last_reliability_map,
    read_rows_csv,
    write_rows_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build mechanism-analysis CSV files offline.")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to one experiment run directory.")
    parser.add_argument(
        "--summary-json",
        type=str,
        default="",
        help="Optional override for summary.json path (default: <run-dir>/metrics/summary.json).",
    )
    parser.add_argument(
        "--history-json",
        type=str,
        default="",
        help="Optional override for history.json path (default: <run-dir>/metrics/history.json).",
    )
    parser.add_argument(
        "--analysis-dir",
        type=str,
        default="",
        help="Output analysis dir (default: <run-dir>/analysis).",
    )
    parser.add_argument(
        "--confidence-csv",
        type=str,
        default="",
        help="Optional confidence/error csv path (default: <analysis-dir>/confidence_error_samples.csv).",
    )
    parser.add_argument(
        "--split-quantile",
        type=float,
        default=0.5,
        help="Quantile for low/high reliability split (default: 0.5).",
    )
    return parser.parse_args()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return default


def main() -> None:
    args = parse_args()

    run_dir = Path(args.run_dir).resolve()
    summary_json = Path(args.summary_json).resolve() if args.summary_json else run_dir / "metrics" / "summary.json"
    history_json = Path(args.history_json).resolve() if args.history_json else run_dir / "metrics" / "history.json"
    analysis_dir = Path(args.analysis_dir).resolve() if args.analysis_dir else run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    confidence_csv = Path(args.confidence_csv).resolve() if args.confidence_csv else analysis_dir / "confidence_error_samples.csv"

    if not summary_json.exists():
        raise FileNotFoundError(f"summary json not found: {summary_json}")
    if not history_json.exists():
        raise FileNotFoundError(f"history json not found: {history_json}")

    summary_payload = _load_json(summary_json)
    history = _load_json(history_json)
    if not isinstance(history, list):
        history = []

    baseline = str(summary_payload.get("baseline", ""))
    primary_metric = str(summary_payload.get("primary_metric", "MAE"))
    higher_is_better = _safe_bool(summary_payload.get("higher_is_better", False), default=False)
    per_client_test = summary_payload.get("per_client_test", {})
    if not isinstance(per_client_test, Mapping):
        per_client_test = {}

    reliability_quality_rows = build_reliability_quality_rows(
        history=history,
        baseline=baseline,
        per_client_metrics=per_client_test,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )
    rho_rows = build_rho_evolution_rows(history=history, baseline=baseline)
    rho_dist_rows = build_rho_distribution_rows(rho_rows)
    residual_rows = build_admm_residual_rows(history=history)

    reliability_map = extract_last_reliability_map(history=history, baseline=baseline)
    group_summary_rows, group_client_rows = build_reliability_group_rows(
        per_client_metrics=per_client_test,
        reliability_map=reliability_map,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        split_quantile=float(args.split_quantile),
    )

    reliability_quality_csv = analysis_dir / "reliability_vs_quality.csv"
    rho_csv = analysis_dir / "rho_evolution.csv"
    rho_dist_csv = analysis_dir / "rho_distribution_by_round.csv"
    residual_csv = analysis_dir / "admm_residuals.csv"
    group_summary_csv = analysis_dir / "reliability_group_performance.csv"
    group_clients_csv = analysis_dir / "reliability_group_clients.csv"

    if reliability_quality_rows:
        write_rows_csv(reliability_quality_csv, reliability_quality_rows)
    if rho_rows:
        write_rows_csv(rho_csv, rho_rows)
    if rho_dist_rows:
        write_rows_csv(rho_dist_csv, rho_dist_rows)
    if residual_rows:
        write_rows_csv(residual_csv, residual_rows)
    if group_summary_rows:
        write_rows_csv(group_summary_csv, group_summary_rows)
    if group_client_rows:
        write_rows_csv(group_clients_csv, group_client_rows)

    confidence_rows: List[Dict[str, Any]] = read_rows_csv(confidence_csv) if confidence_csv.exists() else []

    stats = {
        "run_dir": str(run_dir),
        "baseline": baseline,
        "primary_metric": primary_metric,
        "higher_is_better": bool(higher_is_better),
        "num_confidence_rows": len(confidence_rows),
        "num_reliability_quality_rows": len(reliability_quality_rows),
        "num_rho_rows": len(rho_rows),
        "num_residual_rows": len(residual_rows),
        "num_group_rows": len(group_summary_rows),
        "correlation_confidence_vs_abs_error": compute_correlation(confidence_rows, "confidence", "abs_error"),
        "correlation_confidence_vs_sample_loss": compute_correlation(confidence_rows, "confidence", "sample_loss"),
        "correlation_reliability_vs_quality": compute_correlation(reliability_quality_rows, "reliability", "quality_score"),
    }

    stats_path = analysis_dir / "mechanism_stats.json"
    dump_json(stats_path, stats)

    print("[mechanism-build] done")
    print(f"[mechanism-build] analysis_dir={analysis_dir}")
    print(f"[mechanism-build] stats={stats_path}")


if __name__ == "__main__":
    main()
