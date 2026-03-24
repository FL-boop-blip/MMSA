#!/usr/bin/env python3
"""Parse experiment outputs into a unified paper-oriented manifest.

Scans one or more roots (default: experiments/logs and results), collects:
- per-run summary rows (from summary_rows.csv and summary.json)
- mechanism analysis directories/files
- robustness curve points

Writes normalized outputs under paper_assets/parsed/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple


DEFAULT_SCAN_ROOTS = ["experiments/logs", "results"]

RUN_ROW_FIELDS = [
    "run_name",
    "seed",
    "dataset",
    "partition_mode",
    "num_clients",
    "sample_ratio",
    "local_epochs",
    "method_name",
    "ablation_profile",
    "ablation_name",
    "method_ablation",
    "primary_metric",
    "average_test_metric",
    "worst_client_metric",
    "missing_modality_metric",
    "noisy_client_robustness_metric",
    "total_train_time_sec",
    "avg_round_train_time_sec",
    "avg_round_communication_params",
    "total_communication_params",
    "extra_params",
    "gpu_peak_memory_bytes",
    "rounds_to_best_val",
    "best_validation_metric",
    "run_dir",
    "summary_json",
    "source_kind",
    "source_path",
]

MECHANISM_FILE_KEYS = [
    "confidence_error_samples.csv",
    "reliability_vs_quality.csv",
    "rho_evolution.csv",
    "rho_distribution_by_round.csv",
    "admm_residuals.csv",
    "reliability_group_performance.csv",
    "mechanism_stats.json",
]


@dataclass
class ParseArtifacts:
    run_rows: List[Dict[str, Any]]
    mechanism_entries: List[Dict[str, Any]]
    robustness_points: List[Dict[str, Any]]
    warnings: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse experiment outputs for paper asset generation.")
    parser.add_argument(
        "--scan-roots",
        type=str,
        default=",".join(DEFAULT_SCAN_ROOTS),
        help="Comma-separated directories to scan.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="paper_assets",
        help="Paper asset root output directory.",
    )
    return parser.parse_args()


def _split_csv_list(text: str) -> List[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        v = float(value)
        return v if math.isfinite(v) else float("nan")
    s = str(value).strip()
    if not s:
        return float("nan")
    if s.lower() in {"nan", "none", "null"}:
        return float("nan")
    try:
        v = float(s)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return int(default)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or not path.is_file():
        return []
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return [dict(r) for r in csv.DictReader(f)]
    except Exception:
        return []


def _normalize_run_row(raw: Mapping[str, Any], source_kind: str, source_path: Path) -> Dict[str, Any]:
    row: Dict[str, Any] = {k: raw.get(k, "") for k in RUN_ROW_FIELDS}

    # String fields
    row["run_name"] = str(raw.get("run_name", "")).strip()
    row["dataset"] = str(raw.get("dataset", "")).strip().lower()
    row["partition_mode"] = str(raw.get("partition_mode", "")).strip().lower()
    row["method_name"] = str(raw.get("method_name", "")).strip().lower()
    row["ablation_profile"] = str(raw.get("ablation_profile", "")).strip()
    row["ablation_name"] = str(raw.get("ablation_name", "")).strip()
    row["method_ablation"] = str(raw.get("method_ablation", "")).strip()
    row["primary_metric"] = str(raw.get("primary_metric", "")).strip()
    row["run_dir"] = str(raw.get("run_dir", "")).strip()
    row["summary_json"] = str(raw.get("summary_json", "")).strip()

    # Numeric-ish fields
    row["seed"] = _to_int(raw.get("seed", ""), default=0)
    row["num_clients"] = _to_int(raw.get("num_clients", ""), default=0)
    row["local_epochs"] = _to_int(raw.get("local_epochs", ""), default=0)
    row["rounds_to_best_val"] = _to_int(raw.get("rounds_to_best_val", ""), default=0)

    for key in [
        "sample_ratio",
        "average_test_metric",
        "worst_client_metric",
        "missing_modality_metric",
        "noisy_client_robustness_metric",
        "total_train_time_sec",
        "avg_round_train_time_sec",
        "avg_round_communication_params",
        "total_communication_params",
        "extra_params",
        "gpu_peak_memory_bytes",
        "best_validation_metric",
    ]:
        row[key] = _to_float(raw.get(key))

    if not row["method_ablation"]:
        row["method_ablation"] = row["ablation_name"] or row["method_name"]

    row["source_kind"] = str(source_kind)
    row["source_path"] = str(source_path)
    return row


def _run_row_key(row: Mapping[str, Any]) -> Tuple[str, str, int, str, str]:
    return (
        str(row.get("run_name", "")),
        str(row.get("method_name", "")),
        _to_int(row.get("seed", 0), 0),
        str(row.get("dataset", "")),
        str(row.get("partition_mode", "")),
    )


def _record_from_summary_payload(payload: Mapping[str, Any], summary_path: Path) -> Dict[str, Any]:
    record = payload.get("record") if isinstance(payload.get("record"), dict) else {}
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    eff = payload.get("efficiency") if isinstance(payload.get("efficiency"), dict) else {}
    ablation = payload.get("ablation") if isinstance(payload.get("ablation"), dict) else {}

    out = dict(record)
    out.setdefault("run_name", payload.get("run_name", summary_path.parent.parent.parent.name))
    out.setdefault("method_name", payload.get("baseline", ""))
    out.setdefault("primary_metric", payload.get("primary_metric", ""))

    if "average_test_metric" not in out:
        out["average_test_metric"] = summary.get("average_test_metric", float("nan"))
    if "worst_client_metric" not in out:
        out["worst_client_metric"] = summary.get("worst_client_metric", float("nan"))
    if "missing_modality_metric" not in out:
        out["missing_modality_metric"] = summary.get("missing_modality_metric", float("nan"))
    if "noisy_client_robustness_metric" not in out:
        out["noisy_client_robustness_metric"] = summary.get("noisy_client_robustness_metric", float("nan"))

    for key in [
        "total_train_time_sec",
        "avg_round_train_time_sec",
        "avg_round_communication_params",
        "total_communication_params",
        "extra_params",
        "gpu_peak_memory_bytes",
        "rounds_to_best_val",
        "best_validation_metric",
    ]:
        if key not in out:
            out[key] = eff.get(key, float("nan"))

    out.setdefault("ablation_profile", str(ablation.get("profile", "")))
    out.setdefault("ablation_name", str(ablation.get("name", "")))
    out.setdefault("method_ablation", out.get("ablation_name", "") or out.get("method_name", ""))
    out.setdefault("run_dir", str(summary_path.parent.parent.parent))
    out.setdefault("summary_json", str(summary_path))
    return out


def _collect_rows_from_summary_csv(scan_roots: Sequence[Path], warnings: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for root in scan_roots:
        if not root.exists():
            continue
        for csv_path in sorted(root.glob("**/summary_rows.csv")):
            rows = _read_csv_rows(csv_path)
            if not rows:
                warnings.append(f"empty_or_unreadable_summary_csv: {csv_path}")
                continue
            for raw in rows:
                out.append(_normalize_run_row(raw, source_kind="summary_rows_csv", source_path=csv_path))
    return out


def _collect_rows_from_summary_json(scan_roots: Sequence[Path], warnings: List[str]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for root in scan_roots:
        if not root.exists():
            continue
        for summary_path in sorted(root.glob("**/metrics/summary.json")):
            try:
                payload = json.loads(summary_path.read_text(encoding="utf-8"))
            except Exception:
                warnings.append(f"invalid_summary_json: {summary_path}")
                continue
            raw = _record_from_summary_payload(payload, summary_path)
            out.append(_normalize_run_row(raw, source_kind="summary_json", source_path=summary_path))
    return out


def _dedupe_rows(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[Tuple[str, str, int, str, str], Dict[str, Any]] = {}
    for row in rows:
        key = _run_row_key(row)
        current = best.get(key)
        if current is None:
            best[key] = dict(row)
            continue

        # Prefer CSV rows (usually richer) over JSON fallback rows.
        cur_kind = str(current.get("source_kind", ""))
        new_kind = str(row.get("source_kind", ""))
        if cur_kind == "summary_json" and new_kind == "summary_rows_csv":
            best[key] = dict(row)
    return list(best.values())


def _collect_mechanism_entries(scan_roots: Sequence[Path], warnings: List[str]) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    seen_dirs: Set[str] = set()

    for root in scan_roots:
        if not root.exists():
            continue

        for rel_csv in sorted(root.glob("**/analysis/reliability_vs_quality.csv")):
            analysis_dir = rel_csv.parent
            key = str(analysis_dir.resolve())
            if key in seen_dirs:
                continue
            seen_dirs.add(key)

            files = {}
            present_count = 0
            for name in MECHANISM_FILE_KEYS:
                p = analysis_dir / name
                if p.exists() and p.is_file():
                    files[name] = str(p)
                    present_count += 1
                else:
                    files[name] = ""

            if present_count == 0:
                warnings.append(f"mechanism_dir_without_known_files: {analysis_dir}")
                continue

            entries.append(
                {
                    "analysis_dir": str(analysis_dir),
                    "present_files": files,
                    "num_present_files": present_count,
                }
            )

    return entries


def _collect_robustness_points(scan_roots: Sequence[Path], warnings: List[str]) -> List[Dict[str, Any]]:
    points: List[Dict[str, Any]] = []

    for root in scan_roots:
        if not root.exists():
            continue

        for curve_csv in sorted(root.glob("**/aggregated/*__curve.csv")):
            rows = _read_csv_rows(curve_csv)
            if not rows:
                warnings.append(f"empty_or_unreadable_robustness_curve_csv: {curve_csv}")
                continue

            for row in rows:
                points.append(
                    {
                        "sweep_name": str(row.get("sweep_name", "")).strip(),
                        "sweep_title": str(row.get("sweep_title", "")).strip(),
                        "dataset": str(row.get("dataset", "")).strip().lower(),
                        "method_id": str(row.get("method_id", "")).strip().lower(),
                        "method_display_name": str(row.get("method_display_name", "")).strip(),
                        "x_key": str(row.get("x_key", "")).strip(),
                        "x_label": str(row.get("x_label", "")).strip(),
                        "x_value": _to_float(row.get("x_value")),
                        "y_metric": str(row.get("y_metric", "")).strip(),
                        "y_label": str(row.get("y_label", "")).strip(),
                        "metric_mean": _to_float(row.get("metric_mean")),
                        "metric_std": _to_float(row.get("metric_std")),
                        "num_runs": _to_int(row.get("num_runs", 0), 0),
                        "source_curve_csv": str(curve_csv),
                    }
                )

    return points


def parse_results(scan_roots: Sequence[Path]) -> ParseArtifacts:
    warnings: List[str] = []

    rows_csv = _collect_rows_from_summary_csv(scan_roots=scan_roots, warnings=warnings)
    rows_json = _collect_rows_from_summary_json(scan_roots=scan_roots, warnings=warnings)
    run_rows = _dedupe_rows(rows_csv + rows_json)

    mechanism_entries = _collect_mechanism_entries(scan_roots=scan_roots, warnings=warnings)
    robustness_points = _collect_robustness_points(scan_roots=scan_roots, warnings=warnings)

    if not run_rows:
        warnings.append("no_run_rows_found")
    if not mechanism_entries:
        warnings.append("no_mechanism_entries_found")
    if not robustness_points:
        warnings.append("no_robustness_points_found")

    run_rows = sorted(
        run_rows,
        key=lambda r: (
            str(r.get("dataset", "")),
            str(r.get("partition_mode", "")),
            str(r.get("method_name", "")),
            _to_int(r.get("seed", 0), 0),
            str(r.get("run_name", "")),
        ),
    )

    return ParseArtifacts(
        run_rows=run_rows,
        mechanism_entries=mechanism_entries,
        robustness_points=robustness_points,
        warnings=warnings,
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def export_parsed_results(artifacts: ParseArtifacts, output_root: Path, scan_roots: Sequence[Path]) -> Dict[str, Any]:
    parsed_dir = output_root / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)

    run_rows_csv = parsed_dir / "parsed_run_rows.csv"
    mechanism_csv = parsed_dir / "parsed_mechanism_entries.csv"
    robustness_csv = parsed_dir / "parsed_robustness_points.csv"
    manifest_json = parsed_dir / "parsed_results.json"
    warnings_txt = parsed_dir / "warnings.txt"

    _write_csv(run_rows_csv, artifacts.run_rows, RUN_ROW_FIELDS)

    mechanism_fields = ["analysis_dir", "num_present_files"] + MECHANISM_FILE_KEYS
    mech_rows = []
    for entry in artifacts.mechanism_entries:
        files = entry.get("present_files", {}) if isinstance(entry.get("present_files"), dict) else {}
        row = {
            "analysis_dir": entry.get("analysis_dir", ""),
            "num_present_files": entry.get("num_present_files", 0),
        }
        for key in MECHANISM_FILE_KEYS:
            row[key] = files.get(key, "")
        mech_rows.append(row)
    _write_csv(mechanism_csv, mech_rows, mechanism_fields)

    robustness_fields = [
        "sweep_name",
        "sweep_title",
        "dataset",
        "method_id",
        "method_display_name",
        "x_key",
        "x_label",
        "x_value",
        "y_metric",
        "y_label",
        "metric_mean",
        "metric_std",
        "num_runs",
        "source_curve_csv",
    ]
    _write_csv(robustness_csv, artifacts.robustness_points, robustness_fields)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scan_roots": [str(p) for p in scan_roots],
        "counts": {
            "run_rows": len(artifacts.run_rows),
            "mechanism_entries": len(artifacts.mechanism_entries),
            "robustness_points": len(artifacts.robustness_points),
            "warnings": len(artifacts.warnings),
        },
        "run_rows": artifacts.run_rows,
        "mechanism_entries": artifacts.mechanism_entries,
        "robustness_points": artifacts.robustness_points,
        "warnings": artifacts.warnings,
        "paths": {
            "parsed_dir": str(parsed_dir),
            "run_rows_csv": str(run_rows_csv),
            "mechanism_csv": str(mechanism_csv),
            "robustness_csv": str(robustness_csv),
        },
    }
    manifest_json.write_text(json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False), encoding="utf-8")

    warnings_txt.write_text("\n".join(artifacts.warnings) + ("\n" if artifacts.warnings else ""), encoding="utf-8")
    return manifest


def run_pipeline(scan_roots: Sequence[str], output_dir: str) -> Dict[str, Any]:
    roots = [Path(p).resolve() for p in scan_roots]
    artifacts = parse_results(scan_roots=roots)
    return export_parsed_results(artifacts=artifacts, output_root=Path(output_dir).resolve(), scan_roots=roots)


def main() -> None:
    args = parse_args()
    scan_roots = _split_csv_list(args.scan_roots) or list(DEFAULT_SCAN_ROOTS)
    manifest = run_pipeline(scan_roots=scan_roots, output_dir=str(args.output_dir))

    counts = manifest.get("counts", {})
    print(f"[parse_results] run_rows={counts.get('run_rows', 0)}")
    print(f"[parse_results] mechanism_entries={counts.get('mechanism_entries', 0)}")
    print(f"[parse_results] robustness_points={counts.get('robustness_points', 0)}")
    print(f"[parse_results] warnings={counts.get('warnings', 0)}")
    print(f"[parse_results] parsed_dir={manifest.get('paths', {}).get('parsed_dir', '')}")


if __name__ == "__main__":
    main()
