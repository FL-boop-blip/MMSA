#!/usr/bin/env python3
"""Plot mechanism-analysis figures from CSV files (offline)."""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot mechanism analysis from csv files.")
    parser.add_argument("--analysis-dir", type=str, required=True, help="Directory containing mechanism CSV files.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Figure output dir (default: <analysis-dir>/plots).",
    )
    return parser.parse_args()


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    import csv

    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [dict(r) for r in reader]


def _to_float(x: Any) -> float:
    try:
        out = float(x)
    except Exception:
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _scatter_with_trend(rows: List[Mapping[str, Any]], x_key: str, y_key: str, out_path: Path, title: str, x_label: str, y_label: str) -> bool:
    xs: List[float] = []
    ys: List[float] = []
    for r in rows:
        x = _to_float(r.get(x_key))
        y = _to_float(r.get(y_key))
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    if len(xs) < 2:
        return False

    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)

    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.scatter(x_arr, y_arr, s=12, alpha=0.25, edgecolors="none")

    bins = np.linspace(float(np.min(x_arr)), float(np.max(x_arr)), 11)
    if np.unique(bins).size >= 3:
        centers, means = [], []
        for i in range(len(bins) - 1):
            mask = (x_arr >= bins[i]) & (x_arr < bins[i + 1] if i < len(bins) - 2 else x_arr <= bins[i + 1])
            if np.any(mask):
                centers.append(0.5 * (bins[i] + bins[i + 1]))
                means.append(float(np.mean(y_arr[mask])))
        if centers:
            ax.plot(centers, means, color="tab:red", linewidth=2.0, marker="o", label="Binned Mean")
            ax.legend()

    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def _plot_rho_evolution(rho_rows: List[Mapping[str, Any]], out_path: Path) -> bool:
    post_rows = [r for r in rho_rows if str(r.get("stage", "")) == "post_update"]
    if not post_rows:
        return False

    by_client: Dict[int, List[tuple]] = defaultdict(list)
    for r in post_rows:
        cid = int(_to_float(r.get("client_id")))
        rd = int(_to_float(r.get("round")))
        rho = _to_float(r.get("rho"))
        if math.isfinite(rho):
            by_client[cid].append((rd, rho))

    if not by_client:
        return False

    fig, ax = plt.subplots(figsize=(7.2, 5.0))

    all_points: Dict[int, List[float]] = defaultdict(list)
    for cid, pts in sorted(by_client.items(), key=lambda x: x[0]):
        pts = sorted(pts, key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        for x, y in pts:
            all_points[int(x)].append(float(y))
        ax.plot(xs, ys, linewidth=1.2, alpha=0.35)

    rounds = sorted(all_points.keys())
    mean_rho = [float(np.mean(all_points[r])) for r in rounds]
    ax.plot(rounds, mean_rho, color="black", linewidth=2.2, marker="o", label="Mean rho")

    ax.set_title("Rho Evolution Across Rounds")
    ax.set_xlabel("Round")
    ax.set_ylabel("rho")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def _plot_rho_distribution(dist_rows: List[Mapping[str, Any]], out_path: Path) -> bool:
    if not dist_rows:
        return False

    rows = sorted(dist_rows, key=lambda r: _to_float(r.get("round")))
    rounds = [int(_to_float(r.get("round"))) for r in rows]
    p25 = [float(_to_float(r.get("rho_p25"))) for r in rows]
    p50 = [float(_to_float(r.get("rho_p50"))) for r in rows]
    p75 = [float(_to_float(r.get("rho_p75"))) for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.fill_between(rounds, p25, p75, alpha=0.25, color="tab:blue", label="P25-P75")
    ax.plot(rounds, p50, color="tab:blue", linewidth=2.0, marker="o", label="Median rho")
    ax.set_title("Rho Distribution by Round")
    ax.set_xlabel("Round")
    ax.set_ylabel("rho")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def _plot_residuals(rows: List[Mapping[str, Any]], out_path: Path) -> bool:
    if not rows:
        return False
    rows = sorted(rows, key=lambda r: _to_float(r.get("round")))
    rounds = [int(_to_float(r.get("round"))) for r in rows]
    primal = [_to_float(r.get("mean_primal_residual")) for r in rows]
    dual = [_to_float(r.get("mean_dual_residual")) for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    if any(math.isfinite(v) for v in primal):
        ax.plot(rounds, primal, marker="o", linewidth=2.0, label="Primal Residual")
    if any(math.isfinite(v) for v in dual):
        ax.plot(rounds, dual, marker="s", linewidth=2.0, label="Dual Residual")

    ax.set_title("ADMM Residual Curves")
    ax.set_xlabel("Round")
    ax.set_ylabel("Residual")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def _plot_group_performance(rows: List[Mapping[str, Any]], out_path: Path) -> bool:
    if not rows:
        return False
    idx = {str(r.get("group", "")): r for r in rows}
    low = idx.get("low_reliability")
    high = idx.get("high_reliability")
    if not low or not high:
        return False

    labels = ["Low Reliability", "High Reliability"]
    means = [_to_float(low.get("metric_mean")), _to_float(high.get("metric_mean"))]
    errs = [_to_float(low.get("metric_std")), _to_float(high.get("metric_std"))]

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ax.bar(labels, means, yerr=errs, capsize=6, color=["#8c8c8c", "#1f77b4"], alpha=0.9)
    ax.set_title("High vs Low Reliability Client Performance")
    ax.set_xlabel("Client Group")
    ax.set_ylabel(str(low.get("primary_metric", "metric")))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return True


def main() -> None:
    args = parse_args()
    analysis_dir = Path(args.analysis_dir).resolve()
    out_dir = Path(args.output_dir).resolve() if args.output_dir else analysis_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    confidence_rows = _read_csv(analysis_dir / "confidence_error_samples.csv")
    rel_rows = _read_csv(analysis_dir / "reliability_vs_quality.csv")
    rho_rows = _read_csv(analysis_dir / "rho_evolution.csv")
    rho_dist_rows = _read_csv(analysis_dir / "rho_distribution_by_round.csv")
    residual_rows = _read_csv(analysis_dir / "admm_residuals.csv")
    group_rows = _read_csv(analysis_dir / "reliability_group_performance.csv")

    emitted: List[Path] = []

    if _scatter_with_trend(
        confidence_rows,
        x_key="confidence",
        y_key="abs_error",
        out_path=out_dir / "confidence_vs_error.png",
        title="Confidence vs Sample Error",
        x_label="Confidence",
        y_label="Absolute Error",
    ):
        emitted.append(out_dir / "confidence_vs_error.png")

    if _scatter_with_trend(
        confidence_rows,
        x_key="confidence",
        y_key="sample_loss",
        out_path=out_dir / "confidence_vs_loss.png",
        title="Confidence vs Sample Loss",
        x_label="Confidence",
        y_label="Sample Loss",
    ):
        emitted.append(out_dir / "confidence_vs_loss.png")

    if _scatter_with_trend(
        rel_rows,
        x_key="reliability",
        y_key="quality_score",
        out_path=out_dir / "reliability_vs_quality.png",
        title="Reliability vs Client Quality",
        x_label="Reliability",
        y_label="Client Quality Score",
    ):
        emitted.append(out_dir / "reliability_vs_quality.png")

    if _plot_rho_evolution(rho_rows, out_dir / "rho_evolution.png"):
        emitted.append(out_dir / "rho_evolution.png")

    if _plot_rho_distribution(rho_dist_rows, out_dir / "rho_distribution.png"):
        emitted.append(out_dir / "rho_distribution.png")

    if _plot_residuals(residual_rows, out_dir / "admm_residuals.png"):
        emitted.append(out_dir / "admm_residuals.png")

    if _plot_group_performance(group_rows, out_dir / "high_vs_low_reliability.png"):
        emitted.append(out_dir / "high_vs_low_reliability.png")

    print("[mechanism-plot] done")
    print(f"[mechanism-plot] output_dir={out_dir}")
    for path in emitted:
        print(f"[mechanism-plot] figure={path}")


if __name__ == "__main__":
    main()
