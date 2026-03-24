#!/usr/bin/env python3
"""One-click export for paper assets (tables/figures/markdown summary)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Sequence, Tuple

from make_plots import EFF_METHODS_DEFAULT as PLOT_EFF_METHODS_DEFAULT
from make_plots import make_plots_from_parsed
from make_tables import EFF_METHODS_DEFAULT as TABLE_EFF_METHODS_DEFAULT
from make_tables import make_tables_from_parsed
from parse_results import DEFAULT_SCAN_ROOTS, run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export paper assets from experiment logs.")
    parser.add_argument(
        "--scan-roots",
        type=str,
        default=",".join(DEFAULT_SCAN_ROOTS),
        help="Comma-separated scan roots.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="paper_assets",
        help="Output root for paper assets.",
    )
    parser.add_argument(
        "--eff-methods",
        type=str,
        default=",".join(TABLE_EFF_METHODS_DEFAULT),
        help="Comma-separated methods kept in efficiency table/plot.",
    )
    parser.add_argument(
        "--decimal",
        type=int,
        default=4,
        help="Decimal places for tables.",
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
    except Exception:
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _mean(values: Sequence[float]) -> float:
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


def _is_higher_better_metric(metric_name: str) -> bool:
    metric = str(metric_name).lower()
    return not any(k in metric for k in ("loss", "mae", "mse", "rmse"))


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


def _main_method_summaries(run_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: MutableMapping[Tuple[str, str, str, str], List[Mapping[str, Any]]] = {}
    for r in run_rows:
        if str(r.get("ablation_profile", "")).strip() or str(r.get("ablation_name", "")).strip():
            continue
        dataset = str(r.get("dataset", "")).strip().lower()
        partition = str(r.get("partition_mode", "")).strip().lower()
        metric = str(r.get("primary_metric", "")).strip()
        method = str(r.get("method_name", "")).strip().lower()
        if not dataset or not partition:
            continue
        key = (dataset, partition, metric, method)
        grouped.setdefault(key, []).append(r)

    rows: List[Dict[str, Any]] = []
    for (dataset, partition, metric, method), recs in sorted(grouped.items()):
        rows.append(
            {
                "dataset": dataset,
                "partition_mode": partition,
                "primary_metric": metric,
                "method_name": method,
                "num_runs": len(recs),
                "score_mean": _mean([_to_float(x.get("average_test_metric")) for x in recs]),
            }
        )
    return rows


def _ablation_summaries(run_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: MutableMapping[Tuple[str, str, str, str], List[Mapping[str, Any]]] = {}
    for r in run_rows:
        has_ablation = bool(str(r.get("ablation_profile", "")).strip() or str(r.get("ablation_name", "")).strip())
        method = str(r.get("method_ablation", "")).strip().lower() or str(r.get("method_name", "")).strip().lower()
        method_name = str(r.get("method_name", "")).strip().lower()
        if not has_ablation and method == method_name:
            continue

        dataset = str(r.get("dataset", "")).strip().lower()
        partition = str(r.get("partition_mode", "")).strip().lower()
        metric = str(r.get("primary_metric", "")).strip()
        if not dataset or not partition:
            continue
        key = (dataset, partition, metric, method)
        grouped.setdefault(key, []).append(r)

    rows: List[Dict[str, Any]] = []
    for (dataset, partition, metric, method), recs in sorted(grouped.items()):
        rows.append(
            {
                "dataset": dataset,
                "partition_mode": partition,
                "primary_metric": metric,
                "ablation": method,
                "num_runs": len(recs),
                "score_mean": _mean([_to_float(x.get("average_test_metric")) for x in recs]),
            }
        )
    return rows


def _pick_best_by_context(rows: Sequence[Mapping[str, Any]], key_name: str) -> List[Dict[str, Any]]:
    grouped: MutableMapping[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for r in rows:
        key = (
            str(r.get("dataset", "")).strip(),
            str(r.get("partition_mode", "")).strip(),
            str(r.get("primary_metric", "")).strip(),
        )
        grouped.setdefault(key, []).append(r)

    out: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        dataset, partition, metric = key
        candidates = grouped[key]
        valid = [c for c in candidates if math.isfinite(_to_float(c.get("score_mean")))]
        if not valid:
            continue
        higher_better = _is_higher_better_metric(metric)
        best = max(valid, key=lambda x: _to_float(x.get("score_mean"))) if higher_better else min(
            valid, key=lambda x: _to_float(x.get("score_mean"))
        )
        rec = dict(best)
        rec["dataset"] = dataset
        rec["partition_mode"] = partition
        rec["primary_metric"] = metric
        rec[key_name] = str(best.get(key_name, ""))
        out.append(rec)
    return out


def _rel_path(path: str, root: Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(root.resolve()))
    except Exception:
        return str(p)


def _build_summary_markdown(
    output_root: Path,
    parse_manifest: Mapping[str, Any],
    tables_meta: Mapping[str, Any],
    plots_meta: Mapping[str, Any],
) -> str:
    run_rows = parse_manifest.get("run_rows", []) if isinstance(parse_manifest.get("run_rows", []), list) else []

    main_rows = _main_method_summaries(run_rows)
    main_best = _pick_best_by_context(main_rows, key_name="method_name")

    ablation_rows = _ablation_summaries(run_rows)
    ablation_best = _pick_best_by_context(ablation_rows, key_name="ablation")

    points_csv = Path(str(plots_meta.get("paths", {}).get("efficiency_points_csv", "")))
    eff_points = _read_csv_rows(points_csv)
    eff_context_best: List[str] = []
    eff_grouped: MutableMapping[Tuple[str, str, str], List[Mapping[str, Any]]] = {}
    for r in eff_points:
        key = (
            str(r.get("dataset", "")).strip(),
            str(r.get("partition_mode", "")).strip(),
            str(r.get("primary_metric", "")).strip(),
        )
        eff_grouped.setdefault(key, []).append(r)

    for key in sorted(eff_grouped.keys()):
        dataset, partition, metric = key
        rows = eff_grouped[key]
        valid = [r for r in rows if math.isfinite(_to_float(r.get("cost_total_time_sec_mean"))) and math.isfinite(_to_float(r.get("performance_mean")))]
        if not valid:
            continue
        fastest = min(valid, key=lambda x: _to_float(x.get("cost_total_time_sec_mean")))
        higher_better = _is_higher_better_metric(metric)
        best_perf = max(valid, key=lambda x: _to_float(x.get("performance_mean"))) if higher_better else min(
            valid, key=lambda x: _to_float(x.get("performance_mean"))
        )
        eff_context_best.append(
            "- `{}/{}`: fastest=`{}` ({:.4f}s), best-perf=`{}` ({:.4f})".format(
                dataset,
                partition,
                str(fastest.get("method_display_name", fastest.get("method_name", ""))),
                _to_float(fastest.get("cost_total_time_sec_mean")),
                str(best_perf.get("method_display_name", best_perf.get("method_name", ""))),
                _to_float(best_perf.get("performance_mean")),
            )
        )

    table_paths = tables_meta.get("paths", {}) if isinstance(tables_meta.get("paths"), dict) else {}
    plot_paths = plots_meta.get("paths", {}) if isinstance(plots_meta.get("paths"), dict) else {}

    asset_lines = [
        f"- `{_rel_path(str(table_paths.get('main_tex', '')), output_root.parent)}`",
        f"- `{_rel_path(str(table_paths.get('ablation_tex', '')), output_root.parent)}`",
        f"- `{_rel_path(str(table_paths.get('efficiency_tex', '')), output_root.parent)}`",
    ]
    for k in ["robustness_figures", "mechanism_figures", "efficiency_figures"]:
        for p in plot_paths.get(k, []) if isinstance(plot_paths.get(k), list) else []:
            asset_lines.append(f"- `{_rel_path(str(p), output_root.parent)}`")

    warning_lines: List[str] = []
    for src in [
        parse_manifest.get("warnings", []),
        tables_meta.get("warnings", []),
        plots_meta.get("warnings", []),
    ]:
        if isinstance(src, list):
            for w in src:
                sw = str(w).strip()
                if sw:
                    warning_lines.append(sw)
    warning_lines = sorted(set(warning_lines))

    lines: List[str] = []
    lines.append("# 实验总结草稿")
    lines.append("")
    lines.append(f"生成时间：{datetime.now().isoformat(timespec='seconds')}")
    lines.append("")

    counts = parse_manifest.get("counts", {}) if isinstance(parse_manifest.get("counts"), dict) else {}
    lines.append("## 数据覆盖")
    lines.append(f"- run_rows: {counts.get('run_rows', 0)}")
    lines.append(f"- mechanism_entries: {counts.get('mechanism_entries', 0)}")
    lines.append(f"- robustness_points: {counts.get('robustness_points', 0)}")
    lines.append("")

    lines.append("## 主结果要点")
    if main_best:
        for row in main_best:
            lines.append(
                "- `{}/{}` (`{}`): best=`{}` score={:.4f} (n={})".format(
                    row.get("dataset", ""),
                    row.get("partition_mode", ""),
                    row.get("primary_metric", ""),
                    row.get("method_name", ""),
                    _to_float(row.get("score_mean")),
                    int(_to_float(row.get("num_runs"))),
                )
            )
    else:
        lines.append("- 无主结果可汇总（请检查 summary_rows/summary.json 是否存在）。")
    lines.append("")

    lines.append("## 消融要点")
    if ablation_best:
        for row in ablation_best[:8]:
            lines.append(
                "- `{}/{}` (`{}`): best ablation=`{}` score={:.4f} (n={})".format(
                    row.get("dataset", ""),
                    row.get("partition_mode", ""),
                    row.get("primary_metric", ""),
                    row.get("ablation", ""),
                    _to_float(row.get("score_mean")),
                    int(_to_float(row.get("num_runs"))),
                )
            )
    else:
        lines.append("- 未检测到消融实验行。")
    lines.append("")

    lines.append("## 效率与成本要点")
    if eff_context_best:
        lines.extend(eff_context_best)
    else:
        lines.append("- 未检测到可用的效率对比点。")
    lines.append("")

    lines.append("## 产物清单")
    lines.extend(asset_lines)
    lines.append("")

    lines.append("## Warnings")
    if warning_lines:
        for w in warning_lines:
            lines.append(f"- {w}")
    else:
        lines.append("- 无")
    lines.append("")

    lines.append("## 论文撰写提示")
    lines.append("- 将主结果表与效率表直接插入正文，鲁棒性/机制图放实验章节。")
    lines.append("- 复核主指标方向（越大越好或越小越好）后，再写最终结论措辞。")
    lines.append("- 若 warning 中存在缺失实验，建议补跑后重新导出。")
    lines.append("")

    return "\n".join(lines)


def export_assets(scan_roots: Sequence[str], output_dir: Path, eff_methods: Sequence[str], decimal: int) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    parse_manifest = run_pipeline(scan_roots=list(scan_roots), output_dir=str(output_dir))

    parsed_json = output_dir / "parsed" / "parsed_results.json"
    tables_meta = make_tables_from_parsed(
        parsed_json=parsed_json,
        output_dir=output_dir / "tables",
        eff_methods=eff_methods,
        decimal=int(decimal),
    )
    plots_meta = make_plots_from_parsed(
        parsed_json=parsed_json,
        output_dir=output_dir / "figures",
        eff_methods=eff_methods,
    )

    draft_md = output_dir / "experiment_summary_draft.md"
    draft_md.write_text(
        _build_summary_markdown(
            output_root=output_dir,
            parse_manifest=parse_manifest,
            tables_meta=tables_meta,
            plots_meta=plots_meta,
        ),
        encoding="utf-8",
    )

    all_warnings: List[str] = []
    for src in [parse_manifest.get("warnings", []), tables_meta.get("warnings", []), plots_meta.get("warnings", [])]:
        if isinstance(src, list):
            all_warnings.extend(str(x) for x in src)
    all_warnings = sorted({w for w in all_warnings if str(w).strip()})

    out = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "scan_roots": list(scan_roots),
        "output_dir": str(output_dir),
        "eff_methods": list(eff_methods),
        "parse_manifest": parse_manifest,
        "tables_meta": tables_meta,
        "plots_meta": plots_meta,
        "summary_markdown": str(draft_md),
        "warnings": all_warnings,
        "warning_count": len(all_warnings),
    }

    meta_json = output_dir / "export_meta.json"
    meta_json.write_text(json.dumps(_jsonable(out), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> None:
    args = parse_args()

    scan_roots = _split_csv_list(args.scan_roots) or list(DEFAULT_SCAN_ROOTS)

    default_eff_methods = list(dict.fromkeys(list(TABLE_EFF_METHODS_DEFAULT) + list(PLOT_EFF_METHODS_DEFAULT)))
    eff_methods = _split_csv_list(args.eff_methods) or default_eff_methods

    meta = export_assets(
        scan_roots=scan_roots,
        output_dir=Path(args.output_dir).resolve(),
        eff_methods=eff_methods,
        decimal=int(args.decimal),
    )

    parse_counts = meta.get("parse_manifest", {}).get("counts", {}) if isinstance(meta.get("parse_manifest", {}), dict) else {}
    table_counts = meta.get("tables_meta", {}).get("counts", {}) if isinstance(meta.get("tables_meta", {}), dict) else {}
    plot_counts = meta.get("plots_meta", {}).get("counts", {}) if isinstance(meta.get("plots_meta", {}), dict) else {}

    print(f"[export_paper_assets] run_rows={parse_counts.get('run_rows', 0)}")
    print(f"[export_paper_assets] main_rows={table_counts.get('main_rows', 0)}")
    print(f"[export_paper_assets] ablation_rows={table_counts.get('ablation_rows', 0)}")
    print(f"[export_paper_assets] efficiency_rows={table_counts.get('efficiency_rows', 0)}")
    print(f"[export_paper_assets] robustness_figures={plot_counts.get('robustness_figures', 0)}")
    print(f"[export_paper_assets] mechanism_figures={plot_counts.get('mechanism_figures', 0)}")
    print(f"[export_paper_assets] efficiency_figures={plot_counts.get('efficiency_figures', 0)}")
    print(f"[export_paper_assets] warnings={meta.get('warning_count', 0)}")
    print(f"[export_paper_assets] summary={meta.get('summary_markdown', '')}")


if __name__ == "__main__":
    main()
