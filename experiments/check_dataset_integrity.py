"""Preflight dataset integrity checker for MMSA-style feature pickles.

This script validates that each requested dataset can be resolved by MMSA config
and that the referenced feature pickle is readable.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for path in (REPO_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MMSA.config import get_config_regression  # noqa: E402


@dataclass
class CheckResult:
    dataset: str
    model_name: str
    feature_path: str
    exists: bool
    file_size_bytes: int
    load_ok: bool
    message: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check MMSA dataset feature pickle integrity.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        required=True,
        help="Dataset names, e.g. mosi mosei",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="lf_dnn",
        help="Model name used to resolve MMSA dataset config.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="",
        help="Optional path to write check summary JSON.",
    )
    return parser.parse_args()


def _resolve_feature_path(model_name: str, dataset: str) -> Path:
    cfg = get_config_regression(model_name, dataset)
    feature_path = str(cfg.get("featurePath", "")).strip()
    if not feature_path:
        raise ValueError(f"Config for dataset={dataset}, model={model_name} has empty featurePath")
    return Path(feature_path)


def _check_one(model_name: str, dataset: str) -> CheckResult:
    ds = str(dataset).strip().lower()
    try:
        feature_path = _resolve_feature_path(model_name=model_name, dataset=ds)
    except Exception as exc:
        return CheckResult(
            dataset=ds,
            model_name=model_name,
            feature_path="",
            exists=False,
            file_size_bytes=0,
            load_ok=False,
            message=f"resolve_failed: {type(exc).__name__}: {exc}",
        )

    exists = feature_path.exists()
    file_size = int(feature_path.stat().st_size) if exists else 0
    if not exists:
        return CheckResult(
            dataset=ds,
            model_name=model_name,
            feature_path=str(feature_path),
            exists=False,
            file_size_bytes=0,
            load_ok=False,
            message="feature_path_not_found",
        )

    try:
        with open(feature_path, "rb") as f:
            data = pickle.load(f)

        if not isinstance(data, dict):
            raise TypeError(f"top-level object must be dict, got {type(data)}")

        for split in ("train", "valid", "test"):
            if split not in data:
                raise KeyError(f"missing split '{split}'")

        return CheckResult(
            dataset=ds,
            model_name=model_name,
            feature_path=str(feature_path),
            exists=True,
            file_size_bytes=file_size,
            load_ok=True,
            message="ok",
        )
    except Exception as exc:
        return CheckResult(
            dataset=ds,
            model_name=model_name,
            feature_path=str(feature_path),
            exists=True,
            file_size_bytes=file_size,
            load_ok=False,
            message=f"load_failed: {type(exc).__name__}: {exc}",
        )


def main() -> None:
    args = parse_args()

    datasets = [str(d).strip().lower() for d in args.datasets if str(d).strip()]
    if not datasets:
        raise ValueError("No dataset provided")

    unique_datasets: List[str] = []
    seen = set()
    for ds in datasets:
        if ds not in seen:
            unique_datasets.append(ds)
            seen.add(ds)

    results = [_check_one(model_name=str(args.model_name), dataset=ds) for ds in unique_datasets]

    num_ok = sum(1 for r in results if r.load_ok)
    num_all = len(results)

    print("[dataset-check] model_name=", args.model_name)
    for r in results:
        status = "OK" if r.load_ok else "FAIL"
        print(
            f"[dataset-check][{status}] dataset={r.dataset} "
            f"path={r.feature_path} size={r.file_size_bytes} msg={r.message}"
        )

    print(f"[dataset-check] summary: {num_ok}/{num_all} datasets passed")

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": str(args.model_name),
            "num_ok": int(num_ok),
            "num_total": int(num_all),
            "results": [asdict(r) for r in results],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[dataset-check] wrote {out_path}")

    if num_ok != num_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
