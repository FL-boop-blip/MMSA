"""Robustness sweep runner for federated multimodal experiments.

Features:
- Grid-based sweep config (dotted-key parameter grids).
- Auto-run required methods via experiments/run_experiment.py.
- Auto-collect run-level metrics.
- Auto-aggregate and plot single-figure line charts with matplotlib.
- Export one raw CSV per curve (sweep + dataset + method).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "experiments" / "fed_configs" / "suites" / "robustness_sweep.yaml"
DEFAULT_RUN_SCRIPT = REPO_ROOT / "experiments" / "run_experiment.py"


METHOD_PRESETS: Dict[str, Dict[str, str]] = {
    "fedavg": {
        "baseline": "fedavg",
        "display_name": "FedAvg",
        "config": "experiments/fed_configs/main_results/fedavg.yaml",
    },
    "personalized_baseline": {
        "baseline": "ditto",
        "display_name": "Personalized Baseline",
        "config": "experiments/fed_configs/main_results/ditto.yaml",
    },
    "reliability_weighted_fedavg": {
        "baseline": "reliability_weighted_fedavg",
        "display_name": "Reliability-Weighted FedAvg",
        "config": "experiments/fed_configs/main_results/reliability_weighted_fedavg.yaml",
    },
    "up_admm_lite": {
        "baseline": "up_admm_lite",
        "display_name": "UP-ADMM-lite",
        "config": "experiments/fed_configs/main_results/up_admm_lite.yaml",
    },
}


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    baseline: str
    display_name: str
    config_path: Path


@dataclass(frozen=True)
class SweepSpec:
    name: str
    title: str
    x_key: str
    x_label: str
    y_metric: str
    y_label: str
    grid: Mapping[str, Sequence[Any]]
    fixed_overrides: Mapping[str, Any]


@dataclass(frozen=True)
class Task:
    task_id: str
    sweep_name: str
    sweep_title: str
    dataset: str
    seed: int
    method: MethodSpec
    x_key: str
    x_value: Any
    grid_values: Mapping[str, Any]
    part_csv_path: Path
    log_path: Path
    command: Sequence[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run robustness sweeps and plot results.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(DEFAULT_CONFIG_PATH),
        help="YAML config path for robustness sweeps.",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python executable used to launch run_experiment.py.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="",
        help="Optional override for runtime.output_root in sweep config.",
    )
    parser.add_argument(
        "--only-sweeps",
        type=str,
        default="",
        help="Comma-separated sweep names to run/plot.",
    )
    parser.add_argument(
        "--only-methods",
        type=str,
        default="",
        help="Comma-separated methods to run (keys in method presets/config).",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated datasets override.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="",
        help="Comma-separated seeds override.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print run commands without executing training jobs.",
    )
    parser.add_argument(
        "--skip-run",
        action="store_true",
        help="Skip launching training runs and only aggregate existing raw CSV.",
    )
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Skip matplotlib plotting (still writes aggregate CSVs).",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining tasks if one run fails.",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with `pip install pyyaml`.") from exc

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def _canonical_name(text: str) -> str:
    out = str(text).strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out


def _split_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def _to_cli_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _safe_slug(value: Any) -> str:
    out = str(value).strip().lower()
    out = out.replace(" ", "_").replace("/", "_").replace(":", "_").replace(".", "p")
    out = out.replace("+", "plus").replace("-", "m")
    while "__" in out:
        out = out.replace("__", "_")
    return out


def _to_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return float("nan")
    lower = s.lower()
    if lower in {"nan", "none", "null"}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _normalize_methods(exp_cfg: Mapping[str, Any]) -> List[MethodSpec]:
    raw_methods = exp_cfg.get("methods")
    if raw_methods is None:
        raw_methods = [
            "fedavg",
            "personalized_baseline",
            "reliability_weighted_fedavg",
            "up_admm_lite",
        ]

    specs: List[MethodSpec] = []
    if isinstance(raw_methods, dict):
        items = []
        for method_id, payload in raw_methods.items():
            row = dict(payload) if isinstance(payload, dict) else {}
            row["id"] = method_id
            items.append(row)
    elif isinstance(raw_methods, list):
        items = raw_methods
    else:
        raise ValueError("experiment.methods must be a list or mapping")

    for item in items:
        if isinstance(item, str):
            method_id = _canonical_name(item)
            payload: Dict[str, Any] = {}
        elif isinstance(item, dict):
            method_id = _canonical_name(str(item.get("id", item.get("name", ""))))
            payload = dict(item)
        else:
            raise ValueError(f"Unsupported method spec: {item}")

        if not method_id:
            raise ValueError(f"Invalid method id in spec: {item}")

        preset = METHOD_PRESETS.get(method_id, {})
        baseline = str(payload.get("baseline", preset.get("baseline", method_id)))
        display_name = str(payload.get("display_name", preset.get("display_name", method_id)))
        raw_config = str(payload.get("config", preset.get("config", ""))).strip()
        if not raw_config:
            raise ValueError(f"Missing config path for method '{method_id}'")

        config_path = Path(raw_config)
        if not config_path.is_absolute():
            config_path = REPO_ROOT / config_path
        if not config_path.exists():
            raise FileNotFoundError(f"Method config does not exist: {config_path}")

        specs.append(
            MethodSpec(
                method_id=method_id,
                baseline=baseline,
                display_name=display_name,
                config_path=config_path,
            )
        )

    if not specs:
        raise ValueError("No methods specified for robustness sweep")
    return specs


def _normalize_sweeps(raw_sweeps: Mapping[str, Any]) -> List[SweepSpec]:
    if not isinstance(raw_sweeps, dict) or not raw_sweeps:
        raise ValueError("sweeps must be a non-empty mapping")

    sweeps: List[SweepSpec] = []
    for name, payload in raw_sweeps.items():
        if not isinstance(payload, dict):
            raise ValueError(f"sweep '{name}' must be a mapping")

        x_key = str(payload.get("x_key", "")).strip()
        grid = payload.get("grid", {})
        fixed = payload.get("fixed_overrides", {})
        if not x_key:
            raise ValueError(f"sweep '{name}' missing x_key")
        if not isinstance(grid, dict) or not grid:
            raise ValueError(f"sweep '{name}' missing non-empty grid")
        if x_key not in grid:
            raise ValueError(f"sweep '{name}' x_key='{x_key}' must be a key in grid")
        if not isinstance(fixed, dict):
            raise ValueError(f"sweep '{name}' fixed_overrides must be a mapping")

        for key, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ValueError(f"sweep '{name}' grid['{key}'] must be a non-empty list")

        y_metric = str(payload.get("y_metric", "average_test_metric"))
        sweeps.append(
            SweepSpec(
                name=str(name),
                title=str(payload.get("title", name)),
                x_key=x_key,
                x_label=str(payload.get("x_label", x_key)),
                y_metric=y_metric,
                y_label=str(payload.get("y_label", y_metric)),
                grid=grid,
                fixed_overrides=fixed,
            )
        )

    return sweeps


def _expand_grid(grid: Mapping[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    values = [list(grid[k]) for k in keys]
    combos: List[Dict[str, Any]] = []
    for combo in itertools.product(*values):
        combos.append({k: v for k, v in zip(keys, combo)})
    return combos


def _read_single_row_csv(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return dict(rows[-1]) if rows else {}


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _build_tasks(
    sweep_specs: Sequence[SweepSpec],
    methods: Sequence[MethodSpec],
    datasets: Sequence[str],
    seeds: Sequence[int],
    common_overrides: Mapping[str, Any],
    python_bin: str,
    run_script: Path,
    fed_output_root: Path,
    part_dir: Path,
    log_dir: Path,
) -> List[Task]:
    tasks: List[Task] = []
    idx = 0

    for sweep in sweep_specs:
        combos = _expand_grid(sweep.grid)
        for combo in combos:
            x_value = combo[sweep.x_key]
            for method in methods:
                for dataset in datasets:
                    for seed in seeds:
                        idx += 1
                        task_id = (
                            f"{idx:05d}_{_safe_slug(sweep.name)}_{_safe_slug(dataset)}_"
                            f"{_safe_slug(method.method_id)}_seed{int(seed)}_x{_safe_slug(x_value)}"
                        )

                        part_csv_path = part_dir / f"{task_id}.csv"
                        log_path = log_dir / f"{task_id}.log"

                        overrides: Dict[str, Any] = {}
                        overrides.update(common_overrides)
                        overrides.update(dict(sweep.fixed_overrides))
                        overrides.update(combo)

                        cmd: List[str] = [
                            str(python_bin),
                            str(run_script),
                            "--config",
                            str(method.config_path),
                            "--baseline",
                            str(method.baseline),
                            "--output-root",
                            str(fed_output_root),
                            "--set",
                            f"runtime.summary_csv_path={part_csv_path}",
                            "--set",
                            f"experiment.dataset_name={dataset}",
                            "--set",
                            f"experiment.seed={int(seed)}",
                        ]

                        for key, value in overrides.items():
                            cmd.extend(["--set", f"{key}={_to_cli_value(value)}"])

                        tasks.append(
                            Task(
                                task_id=task_id,
                                sweep_name=sweep.name,
                                sweep_title=sweep.title,
                                dataset=str(dataset),
                                seed=int(seed),
                                method=method,
                                x_key=sweep.x_key,
                                x_value=x_value,
                                grid_values=dict(combo),
                                part_csv_path=part_csv_path,
                                log_path=log_path,
                                command=cmd,
                            )
                        )
    return tasks


def _select_items_by_name(items: Sequence[Any], selected_names: Sequence[str], key_fn) -> List[Any]:
    if not selected_names:
        return list(items)
    selected = {_canonical_name(x) for x in selected_names}
    out = [x for x in items if _canonical_name(str(key_fn(x))) in selected]
    missing = selected - {_canonical_name(str(key_fn(x))) for x in out}
    if missing:
        raise ValueError(f"Unknown names in selection: {sorted(missing)}")
    return out


def _task_to_manifest_row(task: Task, status: str, returncode: int, message: str = "") -> Dict[str, Any]:
    return {
        "task_id": task.task_id,
        "status": status,
        "returncode": int(returncode),
        "message": str(message),
        "sweep_name": task.sweep_name,
        "dataset": task.dataset,
        "seed": int(task.seed),
        "method_id": task.method.method_id,
        "method_baseline": task.method.baseline,
        "x_key": task.x_key,
        "x_value": task.x_value,
        "grid_values": dict(task.grid_values),
        "part_csv_path": str(task.part_csv_path),
        "log_path": str(task.log_path),
        "command": shlex.join(list(task.command)),
    }


def _build_raw_row(task: Task, result_row: Mapping[str, Any], sweep: SweepSpec) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "task_id": task.task_id,
        "sweep_name": task.sweep_name,
        "sweep_title": task.sweep_title,
        "dataset": task.dataset,
        "seed": int(task.seed),
        "method_id": task.method.method_id,
        "method_name": str(result_row.get("method_name", task.method.baseline)),
        "method_display_name": task.method.display_name,
        "x_key": task.x_key,
        "x_value": task.x_value,
        "x_label": sweep.x_label,
        "y_metric": sweep.y_metric,
        "y_label": sweep.y_label,
        "primary_metric": str(result_row.get("primary_metric", "")),
        "average_test_metric": _to_float(result_row.get("average_test_metric")),
        "worst_client_metric": _to_float(result_row.get("worst_client_metric")),
        "missing_modality_metric": _to_float(result_row.get("missing_modality_metric")),
        "noisy_client_robustness_metric": _to_float(result_row.get("noisy_client_robustness_metric")),
        "run_name": str(result_row.get("run_name", "")),
        "run_dir": str(result_row.get("run_dir", "")),
        "summary_json": str(result_row.get("summary_json", "")),
        "part_csv_path": str(task.part_csv_path),
        "task_log_path": str(task.log_path),
    }
    for key, value in task.grid_values.items():
        safe_col = f"grid__{str(key).replace('.', '__')}"
        out[safe_col] = value
    return out


def _metric_stats(values: Sequence[float]) -> Tuple[float, float, int]:
    finite = [float(v) for v in values if not (math.isnan(float(v)) or math.isinf(float(v)))]
    if not finite:
        return float("nan"), float("nan"), 0
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=1)) if len(finite) > 1 else 0.0
    return mean, std, len(finite)


def _try_float(value: Any) -> Optional[float]:
    x = _to_float(value)
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _write_curve_raw_csv(
    rows: Sequence[Mapping[str, Any]],
    path: Path,
    y_metric: str,
) -> None:
    sorted_rows = sorted(
        rows,
        key=lambda r: (
            str(r.get("dataset", "")),
            str(r.get("method_id", "")),
            _to_float(r.get("x_value")),
            str(r.get("seed", "")),
        ),
    )
    fieldnames = [
        "task_id",
        "sweep_name",
        "dataset",
        "seed",
        "method_id",
        "method_display_name",
        "x_key",
        "x_value",
        "y_metric",
        "average_test_metric",
        "worst_client_metric",
        "missing_modality_metric",
        "noisy_client_robustness_metric",
        "run_name",
        "run_dir",
        "summary_json",
        "task_log_path",
    ]
    if y_metric not in fieldnames:
        fieldnames.append(y_metric)

    existing = set(fieldnames)
    for row in sorted_rows:
        for key in row.keys():
            if key.startswith("grid__") and key not in existing:
                fieldnames.append(key)
                existing.add(key)
    _write_csv(path, sorted_rows, fieldnames)


def _aggregate_and_plot(
    raw_rows: Sequence[Mapping[str, Any]],
    sweep_specs: Sequence[SweepSpec],
    method_specs: Sequence[MethodSpec],
    output_dir: Path,
    skip_plot: bool,
) -> Dict[str, Any]:
    aggregate_dir = output_dir / "aggregated"
    curves_dir = output_dir / "curve_raw"
    plots_dir = output_dir / "plots"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    curves_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    method_display = {m.method_id: m.display_name for m in method_specs}
    method_order = [m.method_id for m in method_specs]

    all_aggregate_rows: List[Dict[str, Any]] = []
    emitted_plots: List[str] = []
    emitted_curve_csvs: List[str] = []

    for sweep in sweep_specs:
        sweep_rows = [r for r in raw_rows if str(r.get("sweep_name", "")) == sweep.name]
        if not sweep_rows:
            continue

        datasets = sorted({str(r.get("dataset", "")) for r in sweep_rows if str(r.get("dataset", "")).strip()})
        x_values_in_order = list(sweep.grid[sweep.x_key])

        for dataset in datasets:
            ds_rows = [r for r in sweep_rows if str(r.get("dataset", "")) == dataset]
            if not ds_rows:
                continue

            for method_id in method_order:
                curve_rows = [r for r in ds_rows if str(r.get("method_id", "")) == method_id]
                if not curve_rows:
                    continue
                curve_path = curves_dir / f"{sweep.name}__{dataset}__{method_id}.csv"
                _write_curve_raw_csv(curve_rows, curve_path, y_metric=sweep.y_metric)
                emitted_curve_csvs.append(str(curve_path))

            point_rows: List[Dict[str, Any]] = []
            for method_id in method_order:
                method_rows = [r for r in ds_rows if str(r.get("method_id", "")) == method_id]
                if not method_rows:
                    continue

                for x in x_values_in_order:
                    vals = []
                    for row in method_rows:
                        if str(row.get("x_value")) != str(x):
                            continue
                        metric_value = _to_float(row.get(sweep.y_metric))
                        vals.append(metric_value)
                    mean, std, n = _metric_stats(vals)
                    point_rows.append(
                        {
                            "sweep_name": sweep.name,
                            "sweep_title": sweep.title,
                            "dataset": dataset,
                            "method_id": method_id,
                            "method_display_name": method_display.get(method_id, method_id),
                            "x_key": sweep.x_key,
                            "x_label": sweep.x_label,
                            "x_value": x,
                            "y_metric": sweep.y_metric,
                            "y_label": sweep.y_label,
                            "metric_mean": mean,
                            "metric_std": std,
                            "num_runs": n,
                        }
                    )

            if not point_rows:
                continue

            agg_csv_path = aggregate_dir / f"{sweep.name}__{dataset}__curve.csv"
            _write_csv(
                agg_csv_path,
                point_rows,
                [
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
                ],
            )
            all_aggregate_rows.extend(point_rows)

            if skip_plot:
                continue

            try:
                import matplotlib

                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
            except Exception as exc:
                raise RuntimeError(
                    "matplotlib is required for plotting. Install with `pip install matplotlib`."
                ) from exc

            fig, ax = plt.subplots(figsize=(7.2, 5.2))

            has_line = False
            for method_id in method_order:
                method_points = [r for r in point_rows if str(r.get("method_id", "")) == method_id]
                if not method_points:
                    continue
                y_vals: List[float] = []
                x_plot: List[float] = []
                for x in x_values_in_order:
                    match = [r for r in method_points if str(r.get("x_value")) == str(x)]
                    if not match:
                        continue
                    mean_val = _to_float(match[0].get("metric_mean"))
                    if math.isnan(mean_val) or math.isinf(mean_val):
                        continue
                    x_float = _try_float(x)
                    if x_float is None:
                        continue
                    x_plot.append(x_float)
                    y_vals.append(mean_val)

                if not x_plot:
                    continue
                has_line = True
                ax.plot(
                    x_plot,
                    y_vals,
                    marker="o",
                    linewidth=2.0,
                    label=method_display.get(method_id, method_id),
                )

            if not has_line:
                plt.close(fig)
                continue

            ax.set_xlabel(sweep.x_label)
            ax.set_ylabel(sweep.y_label)
            ax.set_title(f"{sweep.title} ({dataset})")
            ax.grid(True, alpha=0.3)
            ax.legend(title="Method")
            ax.set_xticks([_to_float(x) for x in x_values_in_order])
            fig.tight_layout()

            fig_path = plots_dir / f"{sweep.name}__{dataset}.png"
            fig.savefig(fig_path, dpi=220)
            plt.close(fig)
            emitted_plots.append(str(fig_path))

    if all_aggregate_rows:
        _write_csv(
            aggregate_dir / "all_sweeps_curve_points.csv",
            all_aggregate_rows,
            [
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
            ],
        )

    return {
        "aggregate_dir": str(aggregate_dir),
        "curves_dir": str(curves_dir),
        "plots_dir": str(plots_dir),
        "plot_files": emitted_plots,
        "curve_csv_files": emitted_curve_csvs,
        "num_aggregate_rows": len(all_aggregate_rows),
    }


def _parse_seed_list(raw: Sequence[Any]) -> List[int]:
    out = []
    for x in raw:
        out.append(int(str(x).strip()))
    return out


def main() -> None:
    cli = parse_args()
    cfg_path = Path(cli.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = load_yaml(cfg_path)
    exp_cfg = cfg.get("experiment", {}) if isinstance(cfg.get("experiment"), dict) else {}
    runtime_cfg = cfg.get("runtime", {}) if isinstance(cfg.get("runtime"), dict) else {}

    methods = _normalize_methods(exp_cfg)
    sweeps = _normalize_sweeps(cfg.get("sweeps", {}))

    if cli.only_methods:
        methods = _select_items_by_name(methods, _split_csv_list(cli.only_methods), key_fn=lambda x: x.method_id)
    if cli.only_sweeps:
        sweeps = _select_items_by_name(sweeps, _split_csv_list(cli.only_sweeps), key_fn=lambda x: x.name)

    datasets = exp_cfg.get("datasets", ["mosi"])
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("experiment.datasets must be a non-empty list")
    datasets = [str(x).strip() for x in datasets if str(x).strip()]
    if cli.datasets:
        datasets = _split_csv_list(cli.datasets)
    if not datasets:
        raise ValueError("No datasets selected")

    seeds = exp_cfg.get("seeds", [1111])
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("experiment.seeds must be a non-empty list")
    seeds_int = _parse_seed_list(seeds)
    if cli.seeds:
        seeds_int = _parse_seed_list(_split_csv_list(cli.seeds))

    common_overrides = exp_cfg.get("common_overrides", {})
    if not isinstance(common_overrides, dict):
        raise ValueError("experiment.common_overrides must be a mapping")

    continue_on_error = bool(runtime_cfg.get("continue_on_error", False)) or bool(cli.continue_on_error)
    output_root = Path(str(runtime_cfg.get("output_root", "results/fed_runs/robustness_sweep")))
    if cli.output_root:
        output_root = Path(cli.output_root)
    if not output_root.is_absolute():
        output_root = REPO_ROOT / output_root

    sweep_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_root = output_root / sweep_id
    fed_output_root = run_root / "fed_runs"
    part_dir = run_root / "summary_rows_parts"
    log_dir = run_root / "task_logs"
    run_root.mkdir(parents=True, exist_ok=True)
    fed_output_root.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    run_script = DEFAULT_RUN_SCRIPT
    python_bin = str(cli.python_bin)
    tasks = _build_tasks(
        sweep_specs=sweeps,
        methods=methods,
        datasets=datasets,
        seeds=seeds_int,
        common_overrides=common_overrides,
        python_bin=python_bin,
        run_script=run_script,
        fed_output_root=fed_output_root,
        part_dir=part_dir,
        log_dir=log_dir,
    )

    print(f"[robustness-sweep] config={cfg_path}")
    print(f"[robustness-sweep] sweep_id={sweep_id}")
    print(f"[robustness-sweep] run_root={run_root}")
    print(f"[robustness-sweep] datasets={datasets}")
    print(f"[robustness-sweep] seeds={seeds_int}")
    print(f"[robustness-sweep] methods={[m.method_id for m in methods]}")
    print(f"[robustness-sweep] sweeps={[s.name for s in sweeps]}")
    print(f"[robustness-sweep] total_tasks={len(tasks)}")

    manifest_path = run_root / "tasks_manifest.jsonl"
    raw_rows: List[Dict[str, Any]] = []
    failed = 0

    if not cli.skip_run:
        env = os.environ.copy()
        py_path = env.get("PYTHONPATH", "")
        repo_paths = [str(REPO_ROOT), str(REPO_ROOT / "src")]
        env["PYTHONPATH"] = ":".join(repo_paths + ([py_path] if py_path else []))

        for i, task in enumerate(tasks, start=1):
            print(
                f"[{i}/{len(tasks)}] sweep={task.sweep_name} dataset={task.dataset} "
                f"method={task.method.method_id} seed={task.seed} {task.x_key}={task.x_value}"
            )
            print(f"  cmd: {shlex.join(list(task.command))}")

            if cli.dry_run:
                row = _task_to_manifest_row(task, status="dry_run", returncode=0, message="dry run")
                with open(manifest_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
                continue

            proc = subprocess.run(
                list(task.command),
                cwd=str(REPO_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            output_text = proc.stdout or ""
            task.log_path.write_text(output_text, encoding="utf-8")

            if proc.returncode != 0:
                failed += 1
                msg = f"run_experiment failed, see log: {task.log_path}"
                row = _task_to_manifest_row(task, status="failed", returncode=int(proc.returncode), message=msg)
                with open(manifest_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
                print(f"  ERROR: {msg}")
                if not continue_on_error:
                    break
                continue

            result_row = _read_single_row_csv(task.part_csv_path)
            if not result_row:
                failed += 1
                msg = f"missing summary row csv: {task.part_csv_path}"
                row = _task_to_manifest_row(task, status="failed", returncode=0, message=msg)
                with open(manifest_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
                print(f"  ERROR: {msg}")
                if not continue_on_error:
                    break
                continue

            sweep_spec = next(s for s in sweeps if s.name == task.sweep_name)
            raw_rows.append(_build_raw_row(task, result_row, sweep=sweep_spec))

            row = _task_to_manifest_row(task, status="done", returncode=0, message="ok")
            with open(manifest_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
    else:
        print("[robustness-sweep] skip-run enabled; only aggregate existing raw CSV")

    raw_rows_csv = run_root / "robustness_runs_raw.csv"
    if raw_rows:
        fieldnames = []
        seen = set()
        for row in raw_rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        _write_csv(raw_rows_csv, raw_rows, fieldnames)
    elif raw_rows_csv.exists():
        with open(raw_rows_csv, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            raw_rows = [dict(r) for r in reader]

    if not raw_rows:
        if cli.dry_run:
            print("[robustness-sweep] dry-run completed (no training executed).")
            print(f"[robustness-sweep] manifest={manifest_path}")
            return
        print("[robustness-sweep] no successful rows to aggregate.")
        print(f"[robustness-sweep] manifest={manifest_path}")
        print(f"[robustness-sweep] failed_tasks={failed}")
        return

    agg_info = _aggregate_and_plot(
        raw_rows=raw_rows,
        sweep_specs=sweeps,
        method_specs=methods,
        output_dir=run_root,
        skip_plot=bool(cli.skip_plot),
    )

    summary = {
        "config_path": str(cfg_path),
        "sweep_id": sweep_id,
        "run_root": str(run_root),
        "fed_output_root": str(fed_output_root),
        "raw_rows_csv": str(raw_rows_csv),
        "manifest_path": str(manifest_path),
        "num_tasks": len(tasks),
        "num_success": len(raw_rows),
        "num_failed": int(failed),
        "skip_plot": bool(cli.skip_plot),
        "aggregate": agg_info,
    }
    summary_path = run_root / "robustness_summary.json"
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    print("[robustness-sweep] done")
    print(f"[robustness-sweep] summary={summary_path}")
    print(f"[robustness-sweep] raw_rows_csv={raw_rows_csv}")
    print(f"[robustness-sweep] aggregate_dir={agg_info.get('aggregate_dir')}")
    print(f"[robustness-sweep] curves_dir={agg_info.get('curves_dir')}")
    print(f"[robustness-sweep] plots_dir={agg_info.get('plots_dir')}")
    print(f"[robustness-sweep] failed_tasks={failed}")


if __name__ == "__main__":
    main()
