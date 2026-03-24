"""Aggregate key-ablation runs and export CSV/JSON/LaTeX tables.

This script consumes `summary_rows.csv` produced by `experiments/run_experiment.py`
and summarizes multi-seed ablation performance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate key ablation experiment runs.")
    parser.add_argument(
        "--input-csv",
        type=str,
        default="results/fed_runs/ablations/summary_rows.csv",
        help="Path to global summary_rows.csv.",
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="results/fed_runs/ablations",
        help="Fallback root to scan **/metrics/summary.json if input CSV is missing.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/fed_runs/ablations/tables",
        help="Directory to write aggregated files.",
    )
    parser.add_argument(
        "--decimal",
        type=int,
        default=4,
        help="Decimal places for mean/std formatting.",
    )
    return parser.parse_args()


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return float("nan")
    if s.lower() in {"nan", "none", "null"}:
        return float("nan")
    try:
        return float(s)
    except Exception:
        return float("nan")


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def _read_rows_from_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def _read_rows_from_summary_json(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary_path in sorted(root.glob("**/metrics/summary.json")):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        record = payload.get("record")
        if isinstance(record, dict):
            rows.append(dict(record))
            continue

        summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
        ablation = payload.get("ablation", {}) if isinstance(payload.get("ablation"), dict) else {}
        ablation_name = str(ablation.get("name", ""))
        method_name = str(payload.get("baseline", ""))

        rows.append(
            {
                "run_name": payload.get("run_name", summary_path.parent.parent.parent.name),
                "seed": "",
                "dataset": "",
                "partition_mode": "",
                "num_clients": "",
                "sample_ratio": "",
                "local_epochs": "",
                "method_name": method_name,
                "ablation_profile": str(ablation.get("profile", "")),
                "ablation_name": ablation_name,
                "method_ablation": ablation_name or method_name,
                "primary_metric": payload.get("primary_metric", ""),
                "average_test_metric": summary.get("average_test_metric", float("nan")),
                "worst_client_metric": summary.get("worst_client_metric", float("nan")),
                "missing_modality_metric": summary.get("missing_modality_metric", float("nan")),
                "noisy_client_robustness_metric": summary.get("noisy_client_robustness_metric", float("nan")),
                "run_dir": str(summary_path.parent.parent.parent),
                "summary_json": str(summary_path),
            }
        )
    return rows


def _metric_stats(values: Sequence[float]) -> Tuple[float, float]:
    finite = [float(x) for x in values if not (math.isnan(float(x)) or math.isinf(float(x)))]
    if not finite:
        return float("nan"), float("nan")
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return mean, std


def _pm(mean: float, std: float, decimal: int) -> str:
    if math.isnan(mean):
        return ""
    return f"{mean:.{decimal}f} +/- {std:.{decimal}f}"


def _latex_pm(mean: float, std: float, decimal: int) -> str:
    if math.isnan(mean):
        return "-"
    return f"{mean:.{decimal}f} $\\pm$ {std:.{decimal}f}"


def _safe_seed(value: Any) -> Any:
    try:
        return int(str(value).strip())
    except Exception:
        return value


def _escape_latex(text: str) -> str:
    out = str(text)
    out = out.replace("\\", "\\textbackslash{}")
    out = out.replace("_", "\\_")
    out = out.replace("%", "\\%")
    out = out.replace("&", "\\&")
    return out


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def aggregate_rows(rows: Sequence[Mapping[str, Any]], decimal: int) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, str], List[Mapping[str, Any]]] = defaultdict(list)

    for row in rows:
        dataset = str(row.get("dataset", "")).strip()
        partition_mode = str(row.get("partition_mode", "")).strip()
        method_ablation = (
            str(row.get("method_ablation", "")).strip()
            or str(row.get("ablation_name", "")).strip()
            or str(row.get("method_name", "")).strip()
        )
        key = (dataset, partition_mode, method_ablation)
        grouped[key].append(row)

    out: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys(), key=lambda x: (x[0], x[1], x[2])):
        dataset, partition_mode, method_ablation = key
        records = grouped[key]

        avg_mean, avg_std = _metric_stats([_to_float(r.get("average_test_metric")) for r in records])
        worst_mean, worst_std = _metric_stats([_to_float(r.get("worst_client_metric")) for r in records])
        miss_mean, miss_std = _metric_stats([_to_float(r.get("missing_modality_metric")) for r in records])

        seeds = sorted({_safe_seed(r.get("seed", "")) for r in records}, key=lambda x: str(x))
        seed_list = [str(s) for s in seeds if str(s) != ""]

        out.append(
            {
                "dataset": dataset,
                "partition_mode": partition_mode,
                "method/ablation": method_ablation,
                "num_runs": len(records),
                "num_seeds": len(seed_list),
                "seeds": ",".join(seed_list),
                "average metric": _pm(avg_mean, avg_std, decimal),
                "worst-client metric": _pm(worst_mean, worst_std, decimal),
                "missing-modality metric": _pm(miss_mean, miss_std, decimal),
                "average_metric_mean": avg_mean,
                "average_metric_std": avg_std,
                "worst_client_metric_mean": worst_mean,
                "worst_client_metric_std": worst_std,
                "missing_modality_metric_mean": miss_mean,
                "missing_modality_metric_std": miss_std,
                "average_metric_latex": _latex_pm(avg_mean, avg_std, decimal),
                "worst_client_metric_latex": _latex_pm(worst_mean, worst_std, decimal),
                "missing_modality_metric_latex": _latex_pm(miss_mean, miss_std, decimal),
            }
        )

    return out


def build_latex_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{lllccc}",
        "\\toprule",
        "Dataset & Partition & Method/Ablation & Average Metric & Worst-Client Metric & Missing-Modality Metric \\\\",
        "\\midrule",
    ]

    if not rows:
        lines.append("- & - & - & - & - & - \\\\")
    else:
        for row in rows:
            lines.append(
                "{} & {} & {} & {} & {} & {} \\\\".format(
                    _escape_latex(str(row.get("dataset", ""))),
                    _escape_latex(str(row.get("partition_mode", ""))),
                    _escape_latex(str(row.get("method/ablation", ""))),
                    str(row.get("average_metric_latex", "-")),
                    str(row.get("worst_client_metric_latex", "-")),
                    str(row.get("missing_modality_metric_latex", "-")),
                )
            )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Key ablation results (multi-seed mean $\\pm$ std).}",
            "\\label{tab:key_ablations}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    input_csv = Path(args.input_csv)
    input_root = Path(args.input_root)
    output_dir = Path(args.output_dir)
    decimal = int(args.decimal)

    rows = _read_rows_from_csv(input_csv)
    source = f"csv:{input_csv}"
    if not rows:
        rows = _read_rows_from_summary_json(input_root)
        source = f"summary_json_scan:{input_root}"

    if not rows:
        raise RuntimeError(
            f"No ablation rows found. Checked input_csv={input_csv} and input_root={input_root}."
        )

    cleaned_rows: List[Dict[str, Any]] = []
    for row in rows:
        r = dict(row)
        r["seed"] = _safe_seed(r.get("seed", ""))
        for metric in (
            "average_test_metric",
            "worst_client_metric",
            "missing_modality_metric",
            "noisy_client_robustness_metric",
        ):
            r[metric] = _to_float(r.get(metric))
        cleaned_rows.append(r)

    agg_rows = aggregate_rows(cleaned_rows, decimal=decimal)

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = output_dir / "ablation_rows.raw.csv"
    agg_csv = output_dir / "key_ablations_agg.csv"
    agg_json = output_dir / "key_ablations_agg.json"
    latex_path = output_dir / "key_ablations_table.tex"
    meta_json = output_dir / "aggregation_meta.json"

    raw_fields = sorted({k for row in cleaned_rows for k in row.keys()})
    _write_csv(raw_csv, cleaned_rows, raw_fields)

    agg_fields = [
        "dataset",
        "partition_mode",
        "method/ablation",
        "num_runs",
        "num_seeds",
        "seeds",
        "average metric",
        "worst-client metric",
        "missing-modality metric",
        "average_metric_mean",
        "average_metric_std",
        "worst_client_metric_mean",
        "worst_client_metric_std",
        "missing_modality_metric_mean",
        "missing_modality_metric_std",
    ]
    _write_csv(agg_csv, agg_rows, agg_fields)

    agg_json.write_text(json.dumps(_to_jsonable(agg_rows), indent=2, ensure_ascii=False), encoding="utf-8")
    latex_path.write_text(build_latex_table(agg_rows), encoding="utf-8")

    meta_json.write_text(
        json.dumps(
            _to_jsonable(
                {
                    "source": source,
                    "num_input_rows": len(cleaned_rows),
                    "num_output_rows": len(agg_rows),
                    "outputs": {
                        "raw_csv": str(raw_csv),
                        "agg_csv": str(agg_csv),
                        "agg_json": str(agg_json),
                        "latex": str(latex_path),
                    },
                }
            ),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"[aggregate_ablations] source={source}")
    print(f"[aggregate_ablations] input_rows={len(cleaned_rows)} groups={len(agg_rows)}")
    print(f"[aggregate_ablations] agg_csv={agg_csv}")
    print(f"[aggregate_ablations] latex={latex_path}")


if __name__ == "__main__":
    main()
