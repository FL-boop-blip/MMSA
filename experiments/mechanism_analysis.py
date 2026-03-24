"""Mechanism-analysis helpers (CSV building + lightweight statistics).

This module is designed to be reused by:
- experiments/run_experiment.py (online export, optional)
- analysis/mechanism/build_mechanism_csv.py (offline export)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except Exception:
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return float(out)


def _to_client_metrics(per_client_metrics: Mapping[Any, Mapping[str, Any]]) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for k, v in per_client_metrics.items():
        try:
            cid = int(k)
        except Exception:
            continue
        if not isinstance(v, Mapping):
            continue
        out[cid] = {str(mk): _safe_float(mv) for mk, mv in v.items()}
    return out


def _extract_reliability_info(round_item: Mapping[str, Any], baseline: str) -> Dict[int, Dict[str, float]]:
    baseline_norm = str(baseline).strip().lower()
    key = "rho_update_info" if baseline_norm == "up_admm_lite" else "reliability_info"
    info = round_item.get(key, {})
    if not isinstance(info, Mapping):
        return {}

    out: Dict[int, Dict[str, float]] = {}
    for cid_raw, payload in info.items():
        if not isinstance(payload, Mapping):
            continue
        try:
            cid = int(cid_raw)
        except Exception:
            continue
        out[cid] = {str(k): _safe_float(v) for k, v in payload.items()}
    return out


def extract_last_reliability_map(history: Sequence[Mapping[str, Any]], baseline: str) -> Dict[int, float]:
    for round_item in reversed(list(history)):
        info = _extract_reliability_info(round_item, baseline=baseline)
        if info:
            return {cid: _safe_float(vals.get("reliability")) for cid, vals in info.items()}
    return {}


def build_reliability_quality_rows(
    history: Sequence[Mapping[str, Any]],
    baseline: str,
    per_client_metrics: Mapping[Any, Mapping[str, Any]],
    primary_metric: str,
    higher_is_better: bool,
) -> List[Dict[str, Any]]:
    quality_by_client = _to_client_metrics(per_client_metrics)
    rows: List[Dict[str, Any]] = []

    for round_item in history:
        if not isinstance(round_item, Mapping):
            continue
        round_idx = int(_safe_float(round_item.get("round"), 0.0))

        rel_info = _extract_reliability_info(round_item, baseline=baseline)
        if not rel_info:
            continue

        client_logs = round_item.get("client_logs", {})
        if not isinstance(client_logs, Mapping):
            client_logs = {}

        for cid, info in rel_info.items():
            test_metric = _safe_float(quality_by_client.get(cid, {}).get(primary_metric))
            quality_score = test_metric if higher_is_better else (-test_metric if math.isfinite(test_metric) else float("nan"))

            c_log = client_logs.get(cid, {})
            if not isinstance(c_log, Mapping):
                c_log = {}

            rows.append(
                {
                    "round": round_idx,
                    "client_id": int(cid),
                    "reliability": _safe_float(info.get("reliability")),
                    "avg_confidence": _safe_float(info.get("avg_confidence")),
                    "val_loss": _safe_float(info.get("val_loss")),
                    "cosine_similarity": _safe_float(info.get("cosine_similarity")),
                    "rho": _safe_float(info.get("rho")),
                    "rho_prev": _safe_float(info.get("rho_prev")),
                    "rho_base": _safe_float(info.get("rho_base")),
                    "agg_weight": _safe_float(info.get("agg_weight")),
                    "test_metric": test_metric,
                    "quality_score": quality_score,
                    "primary_metric": str(primary_metric),
                    "higher_is_better": bool(higher_is_better),
                    "client_avg_task_loss": _safe_float(c_log.get("avg_task_loss")),
                    "client_primal_residual": _safe_float(c_log.get("primal_residual")),
                }
            )

    return rows


def build_rho_evolution_rows(
    history: Sequence[Mapping[str, Any]],
    baseline: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    baseline_norm = str(baseline).strip().lower()

    for round_item in history:
        if not isinstance(round_item, Mapping):
            continue
        round_idx = int(_safe_float(round_item.get("round"), 0.0))

        client_logs = round_item.get("client_logs", {})
        if isinstance(client_logs, Mapping):
            for cid_raw, c_log in client_logs.items():
                if not isinstance(c_log, Mapping):
                    continue
                if "rho" not in c_log:
                    continue
                try:
                    cid = int(cid_raw)
                except Exception:
                    continue
                rows.append(
                    {
                        "round": round_idx,
                        "client_id": int(cid),
                        "rho": _safe_float(c_log.get("rho")),
                        "stage": "pre_update",
                        "source": baseline_norm,
                    }
                )

        info = _extract_reliability_info(round_item, baseline=baseline_norm)
        for cid, payload in info.items():
            rows.append(
                {
                    "round": round_idx,
                    "client_id": int(cid),
                    "rho": _safe_float(payload.get("rho")),
                    "rho_prev": _safe_float(payload.get("rho_prev")),
                    "rho_base": _safe_float(payload.get("rho_base")),
                    "reliability": _safe_float(payload.get("reliability")),
                    "avg_confidence": _safe_float(payload.get("avg_confidence")),
                    "val_loss": _safe_float(payload.get("val_loss")),
                    "cosine_similarity": _safe_float(payload.get("cosine_similarity")),
                    "stage": "post_update",
                    "source": baseline_norm,
                }
            )

    return rows


def build_rho_distribution_rows(rho_rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[float]] = {}
    for row in rho_rows:
        if str(row.get("stage", "")) != "post_update":
            continue
        round_idx = int(_safe_float(row.get("round"), 0.0))
        rho = _safe_float(row.get("rho"))
        if not math.isfinite(rho):
            continue
        grouped.setdefault(round_idx, []).append(float(rho))

    out: List[Dict[str, Any]] = []
    for round_idx in sorted(grouped.keys()):
        vals = np.asarray(grouped[round_idx], dtype=float)
        out.append(
            {
                "round": int(round_idx),
                "num_clients": int(vals.size),
                "rho_mean": float(np.mean(vals)),
                "rho_std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "rho_min": float(np.min(vals)),
                "rho_p25": float(np.percentile(vals, 25)),
                "rho_p50": float(np.percentile(vals, 50)),
                "rho_p75": float(np.percentile(vals, 75)),
                "rho_max": float(np.max(vals)),
            }
        )
    return out


def build_admm_residual_rows(history: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for round_item in history:
        if not isinstance(round_item, Mapping):
            continue
        if "mean_primal_residual" not in round_item and "mean_dual_residual" not in round_item:
            continue
        rows.append(
            {
                "round": int(_safe_float(round_item.get("round"), 0.0)),
                "mean_primal_residual": _safe_float(round_item.get("mean_primal_residual")),
                "mean_dual_residual": _safe_float(round_item.get("mean_dual_residual")),
                "z_shift_l2": _safe_float(round_item.get("z_shift_l2")),
            }
        )
    return rows


def _rankdata(values: Sequence[float]) -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(vals.shape[0], dtype=float)
    i = 0
    while i < vals.shape[0]:
        j = i + 1
        while j < vals.shape[0] and vals[order[j]] == vals[order[i]]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def compute_correlation(rows: Sequence[Mapping[str, Any]], x_key: str, y_key: str) -> Dict[str, Any]:
    xs: List[float] = []
    ys: List[float] = []
    for row in rows:
        x = _safe_float(row.get(x_key))
        y = _safe_float(row.get(y_key))
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)

    n = len(xs)
    if n < 2:
        return {
            "x_key": str(x_key),
            "y_key": str(y_key),
            "n": int(n),
            "pearson": float("nan"),
            "spearman": float("nan"),
        }

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)

    if float(np.std(x_arr)) <= 0.0 or float(np.std(y_arr)) <= 0.0:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(x_arr, y_arr)[0, 1])

    rx = _rankdata(x_arr)
    ry = _rankdata(y_arr)
    if float(np.std(rx)) <= 0.0 or float(np.std(ry)) <= 0.0:
        spearman = float("nan")
    else:
        spearman = float(np.corrcoef(rx, ry)[0, 1])

    return {
        "x_key": str(x_key),
        "y_key": str(y_key),
        "n": int(n),
        "pearson": float(pearson),
        "spearman": float(spearman),
    }


def build_reliability_group_rows(
    per_client_metrics: Mapping[Any, Mapping[str, Any]],
    reliability_map: Mapping[int, float],
    primary_metric: str,
    higher_is_better: bool,
    split_quantile: float = 0.5,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    metrics = _to_client_metrics(per_client_metrics)

    pairs: List[Tuple[int, float]] = []
    for cid, rel in reliability_map.items():
        if cid not in metrics:
            continue
        rel_val = _safe_float(rel)
        if math.isfinite(rel_val):
            pairs.append((int(cid), rel_val))

    if len(pairs) < 2:
        return [], []

    pairs = sorted(pairs, key=lambda x: x[1])
    q = min(0.9, max(0.1, _safe_float(split_quantile, 0.5)))
    split_idx = int(round(len(pairs) * q))
    split_idx = min(max(1, split_idx), len(pairs) - 1)

    low_pairs = pairs[:split_idx]
    high_pairs = pairs[split_idx:]

    def _group_summary(group_name: str, group_pairs: Sequence[Tuple[int, float]]) -> Dict[str, Any]:
        vals = [_safe_float(metrics[cid].get(primary_metric)) for cid, _ in group_pairs]
        vals = [v for v in vals if math.isfinite(v)]
        return {
            "group": group_name,
            "num_clients": int(len(group_pairs)),
            "reliability_mean": float(np.mean([r for _, r in group_pairs])) if group_pairs else float("nan"),
            "metric_mean": float(np.mean(vals)) if vals else float("nan"),
            "metric_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "primary_metric": str(primary_metric),
            "higher_is_better": bool(higher_is_better),
            "client_ids": ",".join(str(cid) for cid, _ in group_pairs),
        }

    summary_rows = [
        _group_summary("low_reliability", low_pairs),
        _group_summary("high_reliability", high_pairs),
    ]

    client_rows: List[Dict[str, Any]] = []
    low_set = {cid for cid, _ in low_pairs}
    for cid, rel in pairs:
        metric = _safe_float(metrics[cid].get(primary_metric))
        client_rows.append(
            {
                "client_id": int(cid),
                "group": "low_reliability" if cid in low_set else "high_reliability",
                "reliability": float(rel),
                "metric": metric,
                "primary_metric": str(primary_metric),
            }
        )

    return summary_rows, client_rows


def write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is None:
        ordered: List[str] = []
        seen = set()
        for row in rows:
            for key in row.keys():
                if key not in seen:
                    seen.add(key)
                    ordered.append(str(key))
        fieldnames = ordered

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def read_rows_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def dump_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
