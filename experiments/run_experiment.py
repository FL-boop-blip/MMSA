"""Unified experiment entrypoint for personalized multimodal federated learning.

Supported baselines:
1) local_only
2) fedavg
3) fedprox
4) ditto
5) reliability_weighted_fedavg
6) up_admm_lite

Design principles:
- Reuse original MMSA data/model stack.
- Keep original single-machine MMSA entrypoints untouched.
- Keep configuration schema unified for batch experiments.
- Keep implementation lightweight and easy to ablate.
"""

from __future__ import annotations

import argparse
import csv
import copy
import json
import logging
import math
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader, Dataset, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for path in (REPO_ROOT, SRC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from MMSA.config import get_config_regression
from MMSA.data_loader import MMDataLoader
from MMSA.utils import MetricsTop, setup_seed
from federated import (
    ADMMClient,
    ADMMServer,
    build_client_dataloaders,
    build_client_partitions,
    build_iid_client_indices,
    compute_update_cosine_similarity,
    estimate_reliability,
)
from models_fed import FedMultimodalModelWrapper, build_mmsa_backbone
from mechanism_analysis import (
    build_admm_residual_rows,
    build_reliability_group_rows,
    build_reliability_quality_rows,
    build_rho_distribution_rows,
    build_rho_evolution_rows,
    compute_correlation,
    dump_json,
    extract_last_reliability_map,
    write_rows_csv,
)


BASELINE_CHOICES = {
    "local_only",
    "fedavg",
    "fedprox",
    "ditto",
    "reliability_weighted_fedavg",
    "up_admm_lite",
}


ABLATION_DEFAULT_PROFILE = "A"


ABLATION_PROFILE_ALIASES = {
    "a": "A",
    "a_full": "A",
    "full": "A",
    "full_model": "A",
    "up_admm_lite": "A",
    "b": "B",
    "b_no_uncertainty": "B",
    "remove_uncertainty_head": "B",
    "c": "C",
    "c_fixed_rho": "C",
    "fixed_rho": "C",
    "d": "D",
    "d_no_personalized": "D",
    "remove_personalized_head": "D",
    "e": "E",
    "e_rel_fedavg": "E",
    "reliability_weighted_fedavg": "E",
    "f": "F",
    "f_confidence_only": "F",
    "confidence_only": "F",
}


ABLATION_PROFILE_SPECS: Dict[str, Dict[str, Any]] = {
    "A": {
        "name": "A_full_model_UP_ADMM_lite",
        "description": "Full UP-ADMM-lite (uncertainty head + adaptive rho + personalized head).",
        "set": {
            "experiment.baseline": "up_admm_lite",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": True,
            "mmsa_overrides.enable_confidence_fusion": True,
            "mmsa_overrides.enable_personalized_head": True,
            "algorithms.up_admm_lite.use_model_confidence": True,
            "algorithms.up_admm_lite.reliability.mode": "full",
        },
    },
    "B": {
        "name": "B_remove_uncertainty_head",
        "description": "Remove uncertainty head (disable confidence head/fusion; confidence signal fixed to constant proxy).",
        "set": {
            "experiment.baseline": "up_admm_lite",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": False,
            "mmsa_overrides.enable_confidence_fusion": False,
            "mmsa_overrides.enable_personalized_head": True,
            "algorithms.up_admm_lite.use_model_confidence": False,
            "algorithms.up_admm_lite.reliability.mode": "full",
        },
    },
    "C": {
        "name": "C_fixed_rho",
        "description": "Remove reliability-aware adaptive rho and use fixed rho.",
        "set": {
            "experiment.baseline": "up_admm_lite",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": True,
            "mmsa_overrides.enable_confidence_fusion": True,
            "mmsa_overrides.enable_personalized_head": True,
            "algorithms.up_admm_lite.use_model_confidence": True,
            "algorithms.up_admm_lite.reliability.mode": "fixed",
        },
    },
    "D": {
        "name": "D_remove_personalized_head",
        "description": "Disable personalized residual head and keep shared branch only.",
        "set": {
            "experiment.baseline": "up_admm_lite",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": True,
            "mmsa_overrides.enable_confidence_fusion": True,
            "mmsa_overrides.enable_personalized_head": False,
            "algorithms.up_admm_lite.use_model_confidence": True,
            "algorithms.up_admm_lite.reliability.mode": "full",
        },
    },
    "E": {
        "name": "E_replace_ADMM_with_rel_weighted_FedAvg",
        "description": "Replace ADMM with reliability-weighted FedAvg baseline.",
        "set": {
            "experiment.baseline": "reliability_weighted_fedavg",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": True,
            "mmsa_overrides.enable_confidence_fusion": True,
            "mmsa_overrides.enable_personalized_head": False,
            "algorithms.reliability_weighted_fedavg.mode": "full",
            "algorithms.reliability_weighted_fedavg.use_model_confidence": True,
        },
    },
    "F": {
        "name": "F_confidence_only_reliability",
        "description": "Use confidence-only reliability (without val-loss/cosine in reliability score).",
        "set": {
            "experiment.baseline": "up_admm_lite",
            "experiment.model_name": "up_admm_lite",
            "mmsa_overrides.enable_uncertainty_head": True,
            "mmsa_overrides.enable_confidence_fusion": True,
            "mmsa_overrides.enable_personalized_head": True,
            "algorithms.up_admm_lite.use_model_confidence": True,
            "algorithms.up_admm_lite.reliability.mode": "confidence_only",
        },
    },
}


def _canonicalize_ablation_profile(profile: str) -> str:
    raw = str(profile).strip()
    if not raw:
        return ""
    if raw.upper() in ABLATION_PROFILE_SPECS:
        return raw.upper()

    key = raw.lower().replace("-", "_").replace(" ", "_")
    if key in ABLATION_PROFILE_ALIASES:
        return ABLATION_PROFILE_ALIASES[key]

    raise ValueError(
        f"Unsupported ablation profile: {profile}. "
        f"Expected one of {sorted(ABLATION_PROFILE_SPECS.keys())} or known aliases."
    )


def _apply_ablation_profile(cfg: MutableMapping[str, Any]) -> Dict[str, Any]:
    ablation_cfg = cfg.setdefault("ablation", {})
    enabled = bool(ablation_cfg.get("enabled", False))
    raw_profile = str(ablation_cfg.get("profile", "")).strip()

    if not enabled and not raw_profile:
        return {"enabled": False}

    profile = _canonicalize_ablation_profile(raw_profile or ABLATION_DEFAULT_PROFILE)
    spec = ABLATION_PROFILE_SPECS[profile]

    for dotted_key, value in spec.get("set", {}).items():
        _set_dotted(cfg, dotted_key, value)

    # Optional extra overrides from config for quick ablation variants.
    extra_overrides = ablation_cfg.get("overrides", {})
    if isinstance(extra_overrides, dict):
        for dotted_key, value in extra_overrides.items():
            _set_dotted(cfg, str(dotted_key), value)

    ablation_name = str(ablation_cfg.get("name", spec["name"]))
    ablation_description = str(ablation_cfg.get("description", spec["description"]))
    ablation_tag = str(ablation_cfg.get("tag", profile))

    ablation_cfg["enabled"] = True
    ablation_cfg["profile"] = profile
    ablation_cfg["name"] = ablation_name
    ablation_cfg["description"] = ablation_description
    ablation_cfg["tag"] = ablation_tag

    # TODO(research): confirm whether ablation E should keep the same backbone as A-D/F for fairness.
    return {
        "enabled": True,
        "profile": profile,
        "name": ablation_name,
        "description": ablation_description,
        "tag": ablation_tag,
    }



@dataclass
class RuntimePaths:
    run_name: str
    run_dir: Path
    log_path: Path
    metrics_path: Path
    history_path: Path
    checkpoint_dir: Path
    config_snapshot_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified federated experiment runner")
    parser.add_argument("--config", type=str, required=True, help="YAML config path")
    parser.add_argument(
        "--baseline",
        type=str,
        default="",
        help="Optional override for experiment.baseline",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="",
        help="Optional override for runtime.output_root",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Generic dotted-key config override, e.g. --set federated.partition_mode=label_skew",
    )
    return parser.parse_args()


def load_yaml(path: str) -> Dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with `pip install pyyaml`.") from exc

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a dict: {path}")
    return data


def _parse_override_value(raw: str) -> Any:
    value = str(raw).strip()
    lower = value.lower()
    if lower in {"true", "false"}:
        return lower == "true"
    if lower in {"none", "null"}:
        return None

    if value and ((value[0] == "[" and value[-1] == "]") or (value[0] == "{" and value[-1] == "}")):
        try:
            return json.loads(value)
        except Exception:
            pass

    try:
        if any(ch in value for ch in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _set_dotted(cfg: MutableMapping[str, Any], dotted_key: str, value: Any) -> None:
    parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
    if not parts:
        raise ValueError(f"Invalid override key: {dotted_key}")

    node: MutableMapping[str, Any] = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            node[part] = {}
        node = node[part]
    node[parts[-1]] = value


def _apply_cli_overrides(cfg: MutableMapping[str, Any], overrides: Sequence[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be KEY=VALUE: {item}")
        key, raw_value = item.split("=", 1)
        _set_dotted(cfg, key.strip(), _parse_override_value(raw_value))


def ensure_runtime_keys(args: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Fill fields expected by original MMSA data loader/runtime."""
    args["custom_feature"] = args.get("custom_feature", "")
    args["feature_T"] = args.get("feature_T", "")
    args["feature_A"] = args.get("feature_A", "")
    args["feature_V"] = args.get("feature_V", "")
    args["train_mode"] = args.get("train_mode", "regression")
    args["cur_seed"] = int(args.get("cur_seed", 1))
    return args


def _is_higher_better_metric(metric_name: str) -> bool:
    lower_keywords = ("loss", "mae", "mse", "rmse")
    return not any(k in metric_name.lower() for k in lower_keywords)


def _select_primary_metric(train_mode: str, requested: Optional[str]) -> str:
    if requested:
        return str(requested)
    return "MAE" if str(train_mode).lower() == "regression" else "Has0_acc_2"


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


SUMMARY_ROW_FIELDS = [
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
]


def _write_single_row_csv(path: Path, row: Mapping[str, Any], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _append_row_csv(path: Path, row: Mapping[str, Any], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _clone_state_dict(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def _average_state_dict(
    local_states: Sequence[Mapping[str, torch.Tensor]],
    local_weights: Sequence[float],
) -> Dict[str, torch.Tensor]:
    if not local_states:
        raise ValueError("local_states must not be empty")

    total_weight = float(sum(max(float(w), 0.0) for w in local_weights))
    if total_weight <= 0:
        local_weights = [1.0 for _ in local_states]
        total_weight = float(len(local_states))

    out: Dict[str, torch.Tensor] = {}
    keys = list(local_states[0].keys())
    for key in keys:
        acc = None
        for state, w in zip(local_states, local_weights):
            weight = max(float(w), 0.0) / total_weight
            tensor = state[key].detach().cpu()
            acc = tensor * weight if acc is None else acc + tensor * weight
        out[key] = acc
    return out


def _sub_state_dict(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: a[k] - b[k] for k in a.keys() if k in b}


def _state_numel(state: Mapping[str, torch.Tensor]) -> int:
    total = 0
    for value in state.values():
        if torch.is_tensor(value):
            total += int(value.numel())
    return int(total)


def _finite_mean(values: Sequence[float]) -> float:
    finite = [float(x) for x in values if math.isfinite(float(x))]
    if not finite:
        return float("nan")
    return float(np.mean(finite))


class SimpleEfficiencyProfiler:
    """Lightweight runtime/communication profiler for federated loops."""

    def __init__(self, method_name: str, device: torch.device, logger: Optional[logging.Logger] = None):
        self.method_name = str(method_name)
        self.device = device
        self.logger = logger

        self._train_start = time.perf_counter()
        self._current_round_idx: Optional[int] = None
        self._current_round_start: Optional[float] = None

        self.round_records: List[Dict[str, Any]] = []
        self.extra_params: int = 0

        self._gpu_peak_supported, self._gpu_peak_note = self._detect_gpu_peak_support()
        if self._gpu_peak_supported:
            self._reset_gpu_peak_stats()

    def _detect_gpu_peak_support(self) -> Tuple[bool, str]:
        try:
            if not isinstance(self.device, torch.device) or self.device.type != "cuda":
                return False, "non_cuda_device"
            if not torch.cuda.is_available():
                return False, "cuda_unavailable"
            if not hasattr(torch.cuda, "max_memory_allocated"):
                return False, "no_max_memory_api"
            return True, ""
        except Exception:
            return False, "gpu_peak_probe_failed"

    def _reset_gpu_peak_stats(self) -> None:
        if not self._gpu_peak_supported:
            return
        try:
            if hasattr(torch.cuda, "reset_peak_memory_stats"):
                torch.cuda.reset_peak_memory_stats(self.device)
        except Exception as exc:
            self._gpu_peak_supported = False
            self._gpu_peak_note = f"gpu_peak_reset_failed:{type(exc).__name__}"

    def _read_gpu_peak_bytes(self) -> Optional[int]:
        if not self._gpu_peak_supported:
            return None
        try:
            val = int(torch.cuda.max_memory_allocated(self.device))
            return max(val, 0)
        except Exception as exc:
            self._gpu_peak_supported = False
            self._gpu_peak_note = f"gpu_peak_read_failed:{type(exc).__name__}"
            return None

    def begin_round(self, round_idx: int) -> None:
        self._current_round_idx = int(round_idx)
        self._current_round_start = time.perf_counter()
        self._reset_gpu_peak_stats()

    def end_round(
        self,
        communication_upload_params: int,
        communication_download_params: int,
        validation_primary_metric: float,
    ) -> Dict[str, Any]:
        if self._current_round_idx is None or self._current_round_start is None:
            raise RuntimeError("Profiler round was not started")

        elapsed = float(time.perf_counter() - self._current_round_start)
        upload = int(max(int(communication_upload_params), 0))
        download = int(max(int(communication_download_params), 0))
        total_comm = int(upload + download)
        val_metric = float(validation_primary_metric)
        gpu_peak = self._read_gpu_peak_bytes()

        record: Dict[str, Any] = {
            "round": int(self._current_round_idx),
            "round_train_time_sec": elapsed,
            "communication_upload_params": upload,
            "communication_download_params": download,
            "communication_total_params": total_comm,
            "validation_primary_metric": val_metric,
            "gpu_peak_memory_bytes": int(gpu_peak) if gpu_peak is not None else None,
        }
        self.round_records.append(record)

        if self.logger is not None:
            gpu_text = "n/a"
            if gpu_peak is not None:
                gpu_text = f"{float(gpu_peak) / (1024.0 ** 2):.2f}MB"
            val_text = f"{val_metric:.6f}" if math.isfinite(val_metric) else "nan"
            self.logger.info(
                "[profiler][%s] round=%d time=%.3fs comm(up/down/total)=%d/%d/%d val_metric=%s gpu_peak=%s",
                self.method_name,
                int(self._current_round_idx),
                elapsed,
                upload,
                download,
                total_comm,
                val_text,
                gpu_text,
            )

        self._current_round_idx = None
        self._current_round_start = None
        return record

    def set_extra_params(self, extra_params: int) -> None:
        self.extra_params = int(max(int(extra_params), 0))

    def build_summary(self, primary_metric: str, higher_is_better: bool) -> Dict[str, Any]:
        round_times = [float(r.get("round_train_time_sec", 0.0)) for r in self.round_records]
        total_train_time = float(sum(round_times)) if round_times else float(time.perf_counter() - self._train_start)

        comm_round = [int(r.get("communication_total_params", 0)) for r in self.round_records]
        total_comm = int(sum(comm_round))

        valid_pairs: List[Tuple[int, float]] = []
        for r in self.round_records:
            metric = float(r.get("validation_primary_metric", float("nan")))
            if math.isfinite(metric):
                valid_pairs.append((int(r.get("round", 0)), metric))

        best_round = 0
        best_metric = float("nan")
        if valid_pairs:
            if bool(higher_is_better):
                best_round, best_metric = max(valid_pairs, key=lambda x: x[1])
            else:
                best_round, best_metric = min(valid_pairs, key=lambda x: x[1])

        gpu_peaks = [
            int(r["gpu_peak_memory_bytes"])
            for r in self.round_records
            if r.get("gpu_peak_memory_bytes") is not None
        ]
        gpu_peak_max = int(max(gpu_peaks)) if gpu_peaks else None

        return {
            "method_name": self.method_name,
            "primary_metric": str(primary_metric),
            "higher_is_better": bool(higher_is_better),
            "per_round": self.round_records,
            "total_train_time_sec": float(total_train_time),
            "avg_round_train_time_sec": float(np.mean(round_times)) if round_times else float("nan"),
            "total_communication_params": int(total_comm),
            "avg_round_communication_params": float(np.mean(comm_round)) if comm_round else float("nan"),
            "extra_params": int(self.extra_params),
            "gpu_peak_memory_bytes": int(gpu_peak_max) if gpu_peak_max is not None else None,
            "gpu_peak_memory_available": bool(gpu_peak_max is not None),
            "gpu_peak_memory_note": self._gpu_peak_note,
            "best_validation_metric": float(best_metric) if math.isfinite(best_metric) else float("nan"),
            "best_validation_round": int(best_round),
            "rounds_to_best_val": int(best_round),
        }

def _setup_runtime_paths(cfg: Mapping[str, Any]) -> RuntimePaths:
    exp_cfg = cfg.get("experiment", {})
    fed_cfg = cfg.get("federated", {})
    run_cfg = cfg.get("runtime", {})

    baseline = str(exp_cfg.get("baseline", "fedavg"))
    dataset = str(exp_cfg.get("dataset_name", "mosi"))
    model_name = str(exp_cfg.get("model_name", "lf_dnn"))
    seed = int(exp_cfg.get("seed", 1111))
    rounds = int(fed_cfg.get("num_rounds", 1))
    epochs = int(fed_cfg.get("local_epochs", 1))
    clients = int(fed_cfg.get("num_clients", 4))

    now = datetime.now().strftime("%Y%m%d-%H%M%S")
    ablation_cfg = cfg.get("ablation", {}) if isinstance(cfg.get("ablation", {}), dict) else {}
    ablation_tag = str(ablation_cfg.get("tag", "")).strip()

    run_name = f"{now}_{dataset}_{model_name}_{baseline}_seed{seed}_C{clients}_R{rounds}_E{epochs}"
    if ablation_tag:
        run_name = f"{run_name}_AB{ablation_tag}"

    output_root = Path(run_cfg.get("output_root", "results/fed_runs"))
    run_dir = output_root / baseline / run_name
    log_dir = run_dir / "logs"
    checkpoint_dir = run_dir / "checkpoints"
    metric_dir = run_dir / "metrics"

    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    return RuntimePaths(
        run_name=run_name,
        run_dir=run_dir,
        log_path=log_dir / "train.log",
        metrics_path=metric_dir / "summary.json",
        history_path=metric_dir / "history.json",
        checkpoint_dir=checkpoint_dir,
        config_snapshot_path=run_dir / "config.resolved.json",
    )


def _build_logger(log_path: Path, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(f"MMSA.Fed.Runner.{log_path.stem}")
    logger.handlers = []
    logger.setLevel(getattr(logging, str(level).upper(), logging.INFO))

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    logger.propagate = False
    return logger


def _sample_clients(client_ids: Sequence[int], sample_ratio: float, seed: int, round_idx: int) -> List[int]:
    rng = np.random.RandomState(int(seed) + int(round_idx) * 9973)
    k = max(1, int(round(len(client_ids) * float(sample_ratio))))
    k = min(k, len(client_ids))
    picked = rng.choice(client_ids, size=k, replace=False)
    return sorted([int(x) for x in picked.tolist()])


def _extract_prediction(output: Any) -> torch.Tensor:
    if isinstance(output, dict):
        if "M" not in output:
            raise KeyError(f"Model output dict has no key 'M': {list(output.keys())}")
        return output["M"]
    if torch.is_tensor(output):
        return output
    raise TypeError(f"Unsupported model output type: {type(output)}")


def _proxy_batch_confidence(
    outputs: Any,
    preds: torch.Tensor,
    labels: torch.Tensor,
    train_mode: str,
    use_model_confidence: bool = True,
) -> float:
    """Get lightweight confidence proxy for reliability-weighted baselines.

    Priority:
    1) model-provided confidence fields (when enabled)
    2) fallback proxy from prediction quality

    If ``use_model_confidence`` is disabled, returns a neutral constant (0.5).
    This is used for ablations that remove uncertainty/confidence heads.
    """
    if not bool(use_model_confidence):
        return 0.5

    if isinstance(outputs, dict):
        for key in ("Confidences", "confidences"):
            if key in outputs and torch.is_tensor(outputs[key]):
                return float(outputs[key].detach().mean().item())

        keys = [k for k in ("c_t", "c_a", "c_v") if k in outputs and torch.is_tensor(outputs[k])]
        if keys:
            vals = [float(outputs[k].detach().mean().item()) for k in keys]
            return float(sum(vals) / len(vals))

    if str(train_mode).lower() == "classification":
        prob = torch.softmax(preds.detach(), dim=-1)
        conf = torch.max(prob, dim=-1).values
        return float(conf.mean().item())

    # Regression proxy: low error -> high confidence.
    err = torch.abs(preds.detach() - labels.detach())
    conf = torch.exp(-err)
    return float(conf.mean().item())


def _prepare_batch(
    batch: Mapping[str, Any],
    device: torch.device,
    train_mode: str,
    modality_drop: Optional[str] = None,
    noisy_label_std: float = 0.0,
    rng: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    text = batch["text"].to(device)
    audio = batch["audio"].to(device)
    vision = batch["vision"].to(device)
    labels = batch["labels"]["M"].to(device)

    if str(train_mode).lower() == "classification":
        labels = labels.view(-1).long()
    else:
        labels = labels.view(-1, 1)

    if modality_drop == "text":
        text = torch.zeros_like(text)
    elif modality_drop == "audio":
        audio = torch.zeros_like(audio)
    elif modality_drop == "vision":
        vision = torch.zeros_like(vision)

    # Lightweight noisy-client simulation for robustness metric.
    if noisy_label_std > 0 and str(train_mode).lower() == "regression":
        g = rng if rng is not None else torch.Generator(device=device)
        noise = torch.randn(labels.shape, generator=g, device=device) * float(noisy_label_std)
        labels = labels + noise

    return text, audio, vision, labels


def _evaluate_loader(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    modality_drop: Optional[str] = None,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    y_pred, y_true = [], []
    eval_loss = 0.0
    steps = 0

    with torch.no_grad():
        for batch in dataloader:
            text, audio, vision, labels = _prepare_batch(
                batch=batch,
                device=device,
                train_mode=train_mode,
                modality_drop=modality_drop,
            )
            outputs = model(text, audio, vision)
            preds = _extract_prediction(outputs)
            loss = criterion(preds, labels)

            y_pred.append(preds.detach().cpu())
            y_true.append(labels.detach().cpu())
            eval_loss += float(loss.item())
            steps += 1

            if max_batches > 0 and steps >= int(max_batches):
                break

    if not y_pred:
        return {"Loss": float("inf")}

    pred = torch.cat(y_pred, dim=0)
    true = torch.cat(y_true, dim=0)
    result = dict(metric_fn(pred, true))
    result["Loss"] = round(eval_loss / max(steps, 1), 6)
    return result



def _collect_confidence_error_rows_for_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    train_mode: str,
    client_id: int,
    split_name: str,
    max_samples: int,
    use_model_confidence: bool,
) -> List[Dict[str, Any]]:
    """Collect per-sample confidence vs error/loss rows (optional mechanism analysis)."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    sample_idx = 0

    with torch.no_grad():
        for batch in dataloader:
            if len(rows) >= int(max_samples):
                break

            text, audio, vision, labels = _prepare_batch(
                batch=batch,
                device=device,
                train_mode=train_mode,
                modality_drop=None,
            )
            outputs = model(text, audio, vision)
            preds = _extract_prediction(outputs)

            bs = int(labels.size(0))
            if bs <= 0:
                continue

            conf_avg: Optional[torch.Tensor] = None
            conf_t: Optional[torch.Tensor] = None
            conf_a: Optional[torch.Tensor] = None
            conf_v: Optional[torch.Tensor] = None

            if bool(use_model_confidence) and isinstance(outputs, dict):
                raw_conf = outputs.get("Confidences", None)
                if torch.is_tensor(raw_conf):
                    c = raw_conf.detach().float()
                    if c.ndim == 1:
                        c = c.view(-1, 1)
                    if c.size(0) == bs:
                        conf_avg = c.mean(dim=1)
                        if c.size(1) >= 3:
                            conf_t = c[:, 0]
                            conf_a = c[:, 1]
                            conf_v = c[:, 2]

                if conf_avg is None:
                    keys = [k for k in ("c_t", "c_a", "c_v") if k in outputs and torch.is_tensor(outputs[k])]
                    if keys:
                        parts = []
                        for key in keys:
                            cur = outputs[key].detach().float().view(bs, -1).mean(dim=1)
                            parts.append(cur)
                        stack = torch.stack(parts, dim=1)
                        conf_avg = stack.mean(dim=1)
                        if stack.size(1) >= 3:
                            conf_t = stack[:, 0]
                            conf_a = stack[:, 1]
                            conf_v = stack[:, 2]

            if conf_avg is None:
                batch_conf = _proxy_batch_confidence(
                    outputs=outputs,
                    preds=preds,
                    labels=labels,
                    train_mode=train_mode,
                    use_model_confidence=use_model_confidence,
                )
                conf_avg = torch.full((bs,), float(batch_conf), dtype=torch.float32, device=preds.device)

            if str(train_mode).lower() == "classification":
                logits = preds.detach()
                true_cls = labels.detach().view(-1).long()
                pred_cls = torch.argmax(logits, dim=-1)
                abs_err = (pred_cls != true_cls).float()
                sample_loss = F.cross_entropy(logits, true_cls, reduction="none")
            else:
                diff = torch.abs(preds.detach().view(-1) - labels.detach().view(-1))
                abs_err = diff
                sample_loss = diff

            conf_avg_cpu = conf_avg.detach().view(-1).cpu()
            abs_err_cpu = abs_err.detach().view(-1).cpu()
            loss_cpu = sample_loss.detach().view(-1).cpu()
            conf_t_cpu = conf_t.detach().view(-1).cpu() if conf_t is not None else None
            conf_a_cpu = conf_a.detach().view(-1).cpu() if conf_a is not None else None
            conf_v_cpu = conf_v.detach().view(-1).cpu() if conf_v is not None else None

            for i in range(bs):
                if len(rows) >= int(max_samples):
                    break
                rows.append(
                    {
                        "client_id": int(client_id),
                        "split": str(split_name),
                        "sample_index": int(sample_idx),
                        "confidence": float(conf_avg_cpu[i].item()),
                        "confidence_text": float(conf_t_cpu[i].item()) if conf_t_cpu is not None else float("nan"),
                        "confidence_audio": float(conf_a_cpu[i].item()) if conf_a_cpu is not None else float("nan"),
                        "confidence_vision": float(conf_v_cpu[i].item()) if conf_v_cpu is not None else float("nan"),
                        "abs_error": float(abs_err_cpu[i].item()),
                        "sample_loss": float(loss_cpu[i].item()),
                    }
                )
                sample_idx += 1

    return rows


def _build_model_for_client_eval(
    template_model: nn.Module,
    device: torch.device,
    shared_state: Optional[Mapping[str, torch.Tensor]] = None,
    personalized_state: Optional[Mapping[str, torch.Tensor]] = None,
    full_state: Optional[Mapping[str, torch.Tensor]] = None,
) -> nn.Module:
    model = copy.deepcopy(template_model).to(device)

    if full_state:
        model.load_state_dict(dict(full_state), strict=False)
        return model

    if shared_state:
        if hasattr(model, "load_shared_state"):
            model.load_shared_state(dict(shared_state), strict=False)
        elif hasattr(model, "load_shared_state_dict"):
            model.load_shared_state_dict(dict(shared_state))
        else:
            model.load_state_dict(dict(shared_state), strict=False)

    if personalized_state:
        if hasattr(model, "load_personalized_state"):
            model.load_personalized_state(dict(personalized_state), strict=False)
        elif hasattr(model, "load_personalized_state_dict"):
            model.load_personalized_state_dict(dict(personalized_state))
        else:
            model.load_state_dict(dict(personalized_state), strict=False)

    return model


def _export_mechanism_analysis(
    enabled: bool,
    baseline: str,
    runtime_paths: RuntimePaths,
    analysis_cfg: Mapping[str, Any],
    train_mode: str,
    primary_metric: str,
    higher_is_better: bool,
    template_model: nn.Module,
    device: torch.device,
    client_valid_loaders: Mapping[int, DataLoader],
    client_test_loaders: Mapping[int, DataLoader],
    per_client_test: Mapping[int, Mapping[str, float]],
    history: Sequence[Mapping[str, Any]],
    model_context: Mapping[str, Any],
) -> Dict[str, Any]:
    if not bool(enabled):
        return {"enabled": False}

    analysis_dir = runtime_paths.run_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    split_name = str(analysis_cfg.get("confidence_eval_split", "test")).strip().lower()
    max_samples_per_client = int(analysis_cfg.get("max_confidence_samples_per_client", 128))
    split_quantile = float(analysis_cfg.get("reliability_split_quantile", 0.5))
    use_model_confidence = bool(model_context.get("use_model_confidence", True))

    eval_loaders = client_valid_loaders if split_name == "valid" else client_test_loaders

    mode = str(model_context.get("mode", ""))
    confidence_rows: List[Dict[str, Any]] = []

    for cid, loader in eval_loaders.items():
        model = None
        if mode == "global":
            model = _build_model_for_client_eval(
                template_model=template_model,
                device=device,
                shared_state=model_context.get("global_state", {}),
            )
        elif mode == "local_only":
            local_states = model_context.get("local_states", {})
            p_state = local_states.get(int(cid), {}) if isinstance(local_states, Mapping) else {}
            model = _build_model_for_client_eval(
                template_model=template_model,
                device=device,
                full_state=p_state,
            )
        elif mode == "personalized":
            personal_states = model_context.get("personalized_states", {})
            p_state = personal_states.get(int(cid), {}) if isinstance(personal_states, Mapping) else {}
            model = _build_model_for_client_eval(
                template_model=template_model,
                device=device,
                shared_state=model_context.get("shared_state", {}),
                personalized_state=p_state,
            )

        if model is None:
            continue

        rows = _collect_confidence_error_rows_for_model(
            model=model,
            dataloader=loader,
            device=device,
            train_mode=train_mode,
            client_id=int(cid),
            split_name=split_name,
            max_samples=max_samples_per_client,
            use_model_confidence=use_model_confidence,
        )
        confidence_rows.extend(rows)

    confidence_csv = analysis_dir / "confidence_error_samples.csv"
    if confidence_rows:
        write_rows_csv(confidence_csv, confidence_rows)

    reliability_quality_rows = build_reliability_quality_rows(
        history=history,
        baseline=baseline,
        per_client_metrics=per_client_test,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
    )
    reliability_quality_csv = analysis_dir / "reliability_vs_quality.csv"
    if reliability_quality_rows:
        write_rows_csv(reliability_quality_csv, reliability_quality_rows)

    rho_rows = build_rho_evolution_rows(history=history, baseline=baseline)
    rho_csv = analysis_dir / "rho_evolution.csv"
    if rho_rows:
        write_rows_csv(rho_csv, rho_rows)

    rho_dist_rows = build_rho_distribution_rows(rho_rows)
    rho_dist_csv = analysis_dir / "rho_distribution_by_round.csv"
    if rho_dist_rows:
        write_rows_csv(rho_dist_csv, rho_dist_rows)

    residual_rows = build_admm_residual_rows(history=history)
    residual_csv = analysis_dir / "admm_residuals.csv"
    if residual_rows:
        write_rows_csv(residual_csv, residual_rows)

    reliability_map = extract_last_reliability_map(history=history, baseline=baseline)
    group_summary_rows, group_client_rows = build_reliability_group_rows(
        per_client_metrics=per_client_test,
        reliability_map=reliability_map,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        split_quantile=split_quantile,
    )

    group_summary_csv = analysis_dir / "reliability_group_performance.csv"
    group_clients_csv = analysis_dir / "reliability_group_clients.csv"
    if group_summary_rows:
        write_rows_csv(group_summary_csv, group_summary_rows)
    if group_client_rows:
        write_rows_csv(group_clients_csv, group_client_rows)

    corr_conf_error = compute_correlation(confidence_rows, x_key="confidence", y_key="abs_error")
    corr_conf_loss = compute_correlation(confidence_rows, x_key="confidence", y_key="sample_loss")
    corr_rel_quality = compute_correlation(reliability_quality_rows, x_key="reliability", y_key="quality_score")

    stats_payload = {
        "baseline": str(baseline),
        "split": split_name,
        "max_confidence_samples_per_client": int(max_samples_per_client),
        "num_confidence_rows": len(confidence_rows),
        "num_reliability_quality_rows": len(reliability_quality_rows),
        "num_rho_rows": len(rho_rows),
        "num_residual_rows": len(residual_rows),
        "num_group_rows": len(group_summary_rows),
        "correlation_confidence_vs_abs_error": corr_conf_error,
        "correlation_confidence_vs_sample_loss": corr_conf_loss,
        "correlation_reliability_vs_quality": corr_rel_quality,
    }
    stats_path = analysis_dir / "mechanism_stats.json"
    dump_json(stats_path, stats_payload)

    return {
        "enabled": True,
        "analysis_dir": str(analysis_dir),
        "confidence_error_csv": str(confidence_csv) if confidence_rows else "",
        "reliability_quality_csv": str(reliability_quality_csv) if reliability_quality_rows else "",
        "rho_evolution_csv": str(rho_csv) if rho_rows else "",
        "rho_distribution_csv": str(rho_dist_csv) if rho_dist_rows else "",
        "admm_residual_csv": str(residual_csv) if residual_rows else "",
        "reliability_group_performance_csv": str(group_summary_csv) if group_summary_rows else "",
        "reliability_group_clients_csv": str(group_clients_csv) if group_client_rows else "",
        "stats_json": str(stats_path),
        "stats": stats_payload,
    }

def _train_local_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    train_mode: str,
    local_epochs: int,
    learning_rate: float,
    weight_decay: float,
    criterion: nn.Module,
    prox_mu: float = 0.0,
    prox_ref_state: Optional[Mapping[str, torch.Tensor]] = None,
    noisy_label_std: float = 0.0,
    noisy_seed: int = 0,
    round_idx: int = 0,
    client_id: int = 0,
    use_model_confidence: bool = True,
) -> Dict[str, float]:
    model.train()
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )

    total_loss = 0.0
    total_task_loss = 0.0
    total_conf = 0.0
    steps = 0
    total_samples = 0

    g = torch.Generator(device=device)
    g.manual_seed(int(noisy_seed) + 1000003 * int(client_id) + 997 * int(round_idx))

    for _ in range(int(local_epochs)):
        for batch in dataloader:
            text, audio, vision, labels = _prepare_batch(
                batch=batch,
                device=device,
                train_mode=train_mode,
                noisy_label_std=float(noisy_label_std),
                rng=g,
            )

            # Some backbones with BatchNorm need batch_size > 1.
            if text.size(0) < 2:
                continue

            optimizer.zero_grad()
            outputs = model(text, audio, vision)
            preds = _extract_prediction(outputs)
            task_loss = criterion(preds, labels)
            loss = task_loss

            if prox_ref_state is not None and float(prox_mu) > 0:
                prox_term = torch.tensor(0.0, device=device)
                for name, param in model.named_parameters():
                    if name not in prox_ref_state:
                        continue
                    ref = prox_ref_state[name].to(device)
                    prox_term = prox_term + torch.sum((param - ref) ** 2)
                loss = loss + 0.5 * float(prox_mu) * prox_term

            loss.backward()
            optimizer.step()

            bs = int(labels.size(0))
            total_samples += bs
            total_task_loss += float(task_loss.detach().item())
            total_loss += float(loss.detach().item())
            total_conf += _proxy_batch_confidence(
                outputs,
                preds,
                labels,
                train_mode,
                use_model_confidence=use_model_confidence,
            ) * bs
            steps += 1

    avg_conf = (total_conf / float(total_samples)) if total_samples > 0 else 0.5
    return {
        "avg_loss": total_loss / max(steps, 1),
        "avg_task_loss": total_task_loss / max(steps, 1),
        "avg_confidence": float(avg_conf),
        "num_samples": int(total_samples),
        "steps": int(steps),
    }


def _build_eval_client_loaders(
    dataset: Dataset,
    num_clients: int,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Dict[int, DataLoader]:
    idx_map = build_iid_client_indices(
        num_samples=len(dataset),
        num_clients=int(num_clients),
        seed=int(seed),
    )

    loaders: Dict[int, DataLoader] = {}
    for cid, idxs in idx_map.items():
        subset = Subset(dataset, idxs)
        loaders[int(cid)] = DataLoader(
            subset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=int(num_workers),
            drop_last=False,
        )
    return loaders


def _compute_summary_metrics(
    per_client_metrics: Mapping[int, Mapping[str, float]],
    primary_metric: str,
    higher_is_better: bool,
    noisy_clients: Set[int],
    missing_modality_scores: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    values = [float(v[primary_metric]) for v in per_client_metrics.values() if primary_metric in v]
    if not values:
        raise ValueError(f"Primary metric '{primary_metric}' missing in per-client metrics")

    avg_metric = float(np.mean(values))
    worst_metric = float(min(values) if higher_is_better else max(values))

    noisy_vals = [
        float(per_client_metrics[cid][primary_metric])
        for cid in noisy_clients
        if cid in per_client_metrics and primary_metric in per_client_metrics[cid]
    ]
    clean_vals = [
        float(v[primary_metric])
        for cid, v in per_client_metrics.items()
        if cid not in noisy_clients and primary_metric in v
    ]

    noisy_avg = float(np.mean(noisy_vals)) if noisy_vals else avg_metric
    clean_avg = float(np.mean(clean_vals)) if clean_vals else avg_metric
    robustness_gap = (clean_avg - noisy_avg) if higher_is_better else (noisy_avg - clean_avg)

    missing_metric = None
    if missing_modality_scores:
        missing_metric = float(np.mean(list(missing_modality_scores.values())))

    out = {
        "average_test_metric": avg_metric,
        "worst_client_metric": worst_metric,
        "noisy_client_robustness_metric": float(robustness_gap),
        "noisy_client_avg_metric": noisy_avg,
        "clean_client_avg_metric": clean_avg,
    }
    if missing_metric is not None:
        out["missing_modality_metric"] = missing_metric
    return out


def _select_noisy_clients(client_ids: Sequence[int], noisy_ratio: float, seed: int) -> Set[int]:
    ratio = max(0.0, min(1.0, float(noisy_ratio)))
    if ratio <= 0:
        return set()
    rng = np.random.RandomState(int(seed))
    k = max(1, int(round(len(client_ids) * ratio)))
    picked = rng.choice(np.asarray(client_ids), size=k, replace=False)
    return {int(x) for x in picked.tolist()}


def _make_template_model(args: MutableMapping[str, Any], cfg: Mapping[str, Any]) -> nn.Module:
    base_model = build_mmsa_backbone(args)

    model_cfg = cfg.get("model", {})
    use_wrapper = bool(model_cfg.get("use_personalized_wrapper", False))
    if not use_wrapper:
        return base_model

    # TODO(research): verify fusion_key/fusion_dim for each MMSA backbone.
    wrapper = FedMultimodalModelWrapper(
        backbone=base_model,
        fusion_dim=int(model_cfg.get("fusion_dim", 128)),
        out_dim=int(model_cfg.get("out_dim", 1)),
        shared_hidden_dim=int(model_cfg.get("shared_hidden_dim", 0)),
        personalized_hidden_dim=int(model_cfg.get("personalized_hidden_dim", 0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        fusion_key=str(model_cfg.get("fusion_key", "Feature_f")),
        include_backbone_in_shared=bool(model_cfg.get("include_backbone_in_shared", False)),
    )
    wrapper.to(args["device"])
    return wrapper


def _evaluate_global_per_client(
    global_model: nn.Module,
    client_test_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    primary_metric: str,
    missing_modalities: Sequence[str],
) -> Tuple[Dict[int, Dict[str, float]], Dict[str, float]]:
    per_client: Dict[int, Dict[str, float]] = {}
    for cid, loader in client_test_loaders.items():
        per_client[int(cid)] = _evaluate_loader(
            model=global_model,
            dataloader=loader,
            device=device,
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
        )

    missing_scores: Dict[str, float] = {}
    local_states: Dict[int, Dict[str, torch.Tensor]] = {}
    global_state: Dict[str, torch.Tensor] = {}
    global_shared_state: Dict[str, torch.Tensor] = {}
    personal_states: Dict[int, Dict[str, torch.Tensor]] = {}
    for modality in missing_modalities:
        vals = []
        for cid, loader in client_test_loaders.items():
            result = _evaluate_loader(
                model=global_model,
                dataloader=loader,
                device=device,
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
                modality_drop=modality,
            )
            if primary_metric in result:
                vals.append(float(result[primary_metric]))
        if vals:
            missing_scores[modality] = float(np.mean(vals))

    return per_client, missing_scores


def _evaluate_personalized_states(
    template_model: nn.Module,
    shared_state: Mapping[str, torch.Tensor],
    client_personalized_states: Mapping[int, Mapping[str, torch.Tensor]],
    client_test_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    primary_metric: str,
    missing_modalities: Sequence[str],
) -> Tuple[Dict[int, Dict[str, float]], Dict[str, float]]:
    per_client: Dict[int, Dict[str, float]] = {}
    missing_scores: Dict[str, float] = {m: [] for m in missing_modalities}

    for cid, loader in client_test_loaders.items():
        model = copy.deepcopy(template_model).to(device)

        if hasattr(model, "load_shared_state"):
            model.load_shared_state(dict(shared_state), strict=False)
        elif hasattr(model, "load_shared_state_dict"):
            model.load_shared_state_dict(dict(shared_state))
        else:
            model.load_state_dict(dict(shared_state), strict=False)

        p_state = client_personalized_states.get(int(cid), {})
        if p_state:
            if hasattr(model, "load_personalized_state"):
                model.load_personalized_state(dict(p_state), strict=False)
            elif hasattr(model, "load_personalized_state_dict"):
                model.load_personalized_state_dict(dict(p_state))

        result = _evaluate_loader(
            model=model,
            dataloader=loader,
            device=device,
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
        )
        per_client[int(cid)] = result

        for modality in missing_modalities:
            m_result = _evaluate_loader(
                model=model,
                dataloader=loader,
                device=device,
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
                modality_drop=modality,
            )
            if primary_metric in m_result:
                missing_scores[modality].append(float(m_result[primary_metric]))

    missing_agg = {
        m: float(np.mean(vals))
        for m, vals in missing_scores.items()
        if vals
    }
    return per_client, missing_agg


def _run_local_only(
    template_model: nn.Module,
    client_ids: Sequence[int],
    client_train_loaders: Mapping[int, DataLoader],
    client_test_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    fed_cfg: Mapping[str, Any],
    eval_cfg: Mapping[str, Any],
    noisy_clients: Set[int],
    logger: logging.Logger,
    primary_metric: str,
    profiler: Optional[SimpleEfficiencyProfiler] = None,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    rounds = int(fed_cfg.get("num_rounds", 1))
    local_epochs = int(fed_cfg.get("local_epochs", 1))
    lr = float(fed_cfg.get("local_lr", 1e-3))
    wd = float(fed_cfg.get("local_weight_decay", 0.0))
    noisy_std = float(fed_cfg.get("noisy_label_std", 0.0))
    noisy_seed = int(fed_cfg.get("noisy_client_seed", 2026))
    use_model_confidence = bool(fed_cfg.get("use_model_confidence", True))

    states: Dict[int, Dict[str, torch.Tensor]] = {
        cid: _clone_state_dict(template_model.state_dict()) for cid in client_ids
    }
    history: List[Dict[str, Any]] = []

    for round_idx in range(1, rounds + 1):
        if profiler is not None:
            profiler.begin_round(round_idx)

        round_logs = {}
        for cid in client_ids:
            model = copy.deepcopy(template_model).to(device)
            model.load_state_dict(states[cid], strict=False)
            local_log = _train_local_model(
                model=model,
                dataloader=client_train_loaders[cid],
                device=device,
                train_mode=train_mode,
                local_epochs=local_epochs,
                learning_rate=lr,
                weight_decay=wd,
                criterion=criterion,
                noisy_label_std=(noisy_std if cid in noisy_clients else 0.0),
                noisy_seed=noisy_seed,
                round_idx=round_idx,
                client_id=cid,
                use_model_confidence=use_model_confidence,
            )
            states[cid] = _clone_state_dict(model.state_dict())
            round_logs[cid] = local_log

        logger.info("[local_only] round=%d done", round_idx)

        round_efficiency = None
        if profiler is not None:
            round_efficiency = profiler.end_round(
                communication_upload_params=0,
                communication_download_params=0,
                validation_primary_metric=float("nan"),
            )

        history.append(
            {
                "round": round_idx,
                "client_logs": round_logs,
                "round_valid_primary_metric": float("nan"),
                "efficiency": round_efficiency,
            }
        )

    return states, history

def _run_fedavg_family(
    baseline: str,
    template_model: nn.Module,
    client_ids: Sequence[int],
    client_train_loaders: Mapping[int, DataLoader],
    client_valid_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    fed_cfg: Mapping[str, Any],
    algo_cfg: Mapping[str, Any],
    noisy_clients: Set[int],
    logger: logging.Logger,
    primary_metric: str,
    profiler: Optional[SimpleEfficiencyProfiler] = None,
) -> Tuple[Dict[str, torch.Tensor], List[Dict[str, Any]], Dict[int, Dict[str, float]]]:
    rounds = int(fed_cfg.get("num_rounds", 1))
    sample_ratio = float(fed_cfg.get("sample_ratio", fed_cfg.get("client_sample_ratio", 1.0)))
    local_epochs = int(fed_cfg.get("local_epochs", 1))
    lr = float(fed_cfg.get("local_lr", 1e-3))
    wd = float(fed_cfg.get("local_weight_decay", 0.0))
    sample_seed = int(fed_cfg.get("client_sampling_seed", 1111))
    noisy_std = float(fed_cfg.get("noisy_label_std", 0.0))
    noisy_seed = int(fed_cfg.get("noisy_client_seed", 2026))

    global_state = _clone_state_dict(template_model.state_dict())
    history: List[Dict[str, Any]] = []
    last_reliability_info: Dict[int, Dict[str, float]] = {}

    use_model_confidence = bool(algo_cfg.get("use_model_confidence", True))
    mu = float(algo_cfg.get("mu", 0.0)) if baseline == "fedprox" else 0.0

    for round_idx in range(1, rounds + 1):
        if profiler is not None:
            profiler.begin_round(round_idx)

        selected = _sample_clients(client_ids, sample_ratio, sample_seed, round_idx)

        local_states: List[Dict[str, torch.Tensor]] = []
        local_weights: List[float] = []
        round_logs: Dict[int, Dict[str, float]] = {}
        local_updates: Dict[int, Dict[str, torch.Tensor]] = {}

        round_upload_params = 0
        round_download_params = int(len(selected) * _state_numel(global_state))
        round_valid_values: List[float] = []

        for cid in selected:
            model = copy.deepcopy(template_model).to(device)
            model.load_state_dict(global_state, strict=False)

            local_log = _train_local_model(
                model=model,
                dataloader=client_train_loaders[cid],
                device=device,
                train_mode=train_mode,
                local_epochs=local_epochs,
                learning_rate=lr,
                weight_decay=wd,
                criterion=criterion,
                prox_mu=mu,
                prox_ref_state=(global_state if mu > 0 else None),
                noisy_label_std=(noisy_std if cid in noisy_clients else 0.0),
                noisy_seed=noisy_seed,
                round_idx=round_idx,
                client_id=cid,
                use_model_confidence=use_model_confidence,
            )

            state_i = _clone_state_dict(model.state_dict())
            local_states.append(state_i)
            local_weights.append(float(max(local_log["num_samples"], 1)))
            local_updates[cid] = _sub_state_dict(state_i, global_state)
            round_upload_params += _state_numel(state_i)

            val_result = _evaluate_loader(
                model=model,
                dataloader=client_valid_loaders[cid],
                device=device,
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
                max_batches=int(algo_cfg.get("val_max_batches", 1)),
            )
            local_log["val_loss"] = float(val_result.get("Loss", 0.0))
            val_primary = float(val_result.get(primary_metric, float("nan")))
            local_log["val_primary_metric"] = val_primary
            if math.isfinite(val_primary):
                round_valid_values.append(val_primary)
            round_logs[cid] = local_log

        reliability_info: Dict[int, Dict[str, float]] = {}
        if baseline == "reliability_weighted_fedavg":
            mode = str(algo_cfg.get("mode", "full"))
            beta1 = float(algo_cfg.get("beta1", 1.0))
            beta2 = float(algo_cfg.get("beta2", 1.0))
            beta3 = float(algo_cfg.get("beta3", 1.0))
            weight_scale = float(algo_cfg.get("reliability_weight_scale", 1.0))
            ema_decay = float(algo_cfg.get("ema_decay", 0.9))

            ref = None
            for cid in selected:
                u = local_updates[cid]
                if ref is None:
                    ref = {k: v.clone() for k, v in u.items()}
                else:
                    ref = {k: ref[k] + u[k] for k in ref.keys()}
            if ref is None:
                ref = {}
            else:
                ref = {k: v / float(max(len(selected), 1)) for k, v in ref.items()}

            for i, cid in enumerate(selected):
                avg_conf = float(round_logs[cid].get("avg_confidence", 0.5))
                val_loss = float(round_logs[cid].get("val_loss", 0.0))
                cosine = compute_update_cosine_similarity(local_updates[cid], ref)

                reliability = estimate_reliability(
                    avg_confidence=avg_conf,
                    val_loss=val_loss,
                    cosine_similarity=cosine,
                    beta1=beta1,
                    beta2=beta2,
                    beta3=beta3,
                    mode=mode,
                )

                prev_w = float(last_reliability_info.get(cid, {}).get("agg_weight", 1.0))
                target_w = 1.0 + float(weight_scale) * float(reliability)
                agg_weight = float(ema_decay) * prev_w + (1.0 - float(ema_decay)) * target_w

                local_weights[i] = float(local_weights[i]) * max(agg_weight, 1e-6)
                reliability_info[cid] = {
                    "avg_confidence": avg_conf,
                    "val_loss": val_loss,
                    "cosine_similarity": float(cosine),
                    "reliability": float(reliability),
                    "agg_weight": float(agg_weight),
                }

            last_reliability_info = reliability_info

        global_state = _average_state_dict(local_states, local_weights)

        logger.info(
            "[%s] round=%d selected=%s avg_local_loss=%.6f",
            baseline,
            round_idx,
            selected,
            float(np.mean([round_logs[c]["avg_loss"] for c in selected])) if selected else 0.0,
        )

        round_val_metric = _finite_mean(round_valid_values)
        round_efficiency = None
        if profiler is not None:
            round_efficiency = profiler.end_round(
                communication_upload_params=round_upload_params,
                communication_download_params=round_download_params,
                validation_primary_metric=round_val_metric,
            )

        history.append(
            {
                "round": round_idx,
                "selected_clients": selected,
                "client_logs": round_logs,
                "reliability_info": reliability_info,
                "round_valid_primary_metric": round_val_metric,
                "efficiency": round_efficiency,
            }
        )

    return global_state, history, last_reliability_info

def _run_ditto(
    template_model: nn.Module,
    client_ids: Sequence[int],
    client_train_loaders: Mapping[int, DataLoader],
    client_valid_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    fed_cfg: Mapping[str, Any],
    algo_cfg: Mapping[str, Any],
    noisy_clients: Set[int],
    logger: logging.Logger,
    primary_metric: str,
    profiler: Optional[SimpleEfficiencyProfiler] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    rounds = int(fed_cfg.get("num_rounds", 1))
    sample_ratio = float(fed_cfg.get("sample_ratio", fed_cfg.get("client_sample_ratio", 1.0)))
    sample_seed = int(fed_cfg.get("client_sampling_seed", 1111))
    local_epochs = int(fed_cfg.get("local_epochs", 1))
    lr = float(fed_cfg.get("local_lr", 1e-3))
    wd = float(fed_cfg.get("local_weight_decay", 0.0))
    noisy_std = float(fed_cfg.get("noisy_label_std", 0.0))
    noisy_seed = int(fed_cfg.get("noisy_client_seed", 2026))

    ditto_lambda = float(algo_cfg.get("ditto_lambda", 0.1))
    val_max_batches = int(algo_cfg.get("val_max_batches", 1))

    global_state = _clone_state_dict(template_model.state_dict())
    personal_states: Dict[int, Dict[str, torch.Tensor]] = {
        cid: _clone_state_dict(global_state) for cid in client_ids
    }

    history: List[Dict[str, Any]] = []

    for round_idx in range(1, rounds + 1):
        if profiler is not None:
            profiler.begin_round(round_idx)

        selected = _sample_clients(client_ids, sample_ratio, sample_seed, round_idx)
        global_uploads = []
        global_weights = []
        logs = {}

        round_upload_params = 0
        round_download_params = int(len(selected) * _state_numel(global_state))
        round_valid_values: List[float] = []

        for cid in selected:
            global_local_model = copy.deepcopy(template_model).to(device)
            global_local_model.load_state_dict(global_state, strict=False)
            g_log = _train_local_model(
                model=global_local_model,
                dataloader=client_train_loaders[cid],
                device=device,
                train_mode=train_mode,
                local_epochs=local_epochs,
                learning_rate=lr,
                weight_decay=wd,
                criterion=criterion,
                noisy_label_std=(noisy_std if cid in noisy_clients else 0.0),
                noisy_seed=noisy_seed,
                round_idx=round_idx,
                client_id=cid,
            )
            upload_state = _clone_state_dict(global_local_model.state_dict())
            global_uploads.append(upload_state)
            global_weights.append(float(max(g_log["num_samples"], 1)))
            round_upload_params += _state_numel(upload_state)

            personal_model = copy.deepcopy(template_model).to(device)
            personal_model.load_state_dict(personal_states[cid], strict=False)
            p_log = _train_local_model(
                model=personal_model,
                dataloader=client_train_loaders[cid],
                device=device,
                train_mode=train_mode,
                local_epochs=local_epochs,
                learning_rate=lr,
                weight_decay=wd,
                criterion=criterion,
                prox_mu=ditto_lambda,
                prox_ref_state=global_state,
                noisy_label_std=(noisy_std if cid in noisy_clients else 0.0),
                noisy_seed=noisy_seed,
                round_idx=round_idx,
                client_id=cid,
            )
            personal_states[cid] = _clone_state_dict(personal_model.state_dict())

            val_result = _evaluate_loader(
                model=personal_model,
                dataloader=client_valid_loaders[cid],
                device=device,
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
                max_batches=val_max_batches,
            )
            val_primary = float(val_result.get(primary_metric, float("nan")))
            val_loss = float(val_result.get("Loss", 0.0))
            if math.isfinite(val_primary):
                round_valid_values.append(val_primary)

            logs[cid] = {
                "global_branch_loss": g_log["avg_loss"],
                "personal_branch_loss": p_log["avg_loss"],
                "num_samples": g_log["num_samples"],
                "val_loss": val_loss,
                "val_primary_metric": val_primary,
            }

        global_state = _average_state_dict(global_uploads, global_weights)

        logger.info("[ditto] round=%d selected=%s", round_idx, selected)

        round_val_metric = _finite_mean(round_valid_values)
        round_efficiency = None
        if profiler is not None:
            round_efficiency = profiler.end_round(
                communication_upload_params=round_upload_params,
                communication_download_params=round_download_params,
                validation_primary_metric=round_val_metric,
            )

        history.append(
            {
                "round": round_idx,
                "selected_clients": selected,
                "client_logs": logs,
                "round_valid_primary_metric": round_val_metric,
                "efficiency": round_efficiency,
            }
        )

    return global_state, personal_states, history

def _run_up_admm_lite(
    template_model: nn.Module,
    client_ids: Sequence[int],
    client_train_loaders: Mapping[int, DataLoader],
    client_valid_loaders: Mapping[int, DataLoader],
    device: torch.device,
    train_mode: str,
    criterion: nn.Module,
    metric_fn: Callable[[torch.Tensor, torch.Tensor], Dict[str, float]],
    fed_cfg: Mapping[str, Any],
    admm_cfg: Mapping[str, Any],
    noisy_clients: Set[int],
    logger: logging.Logger,
    primary_metric: str,
    profiler: Optional[SimpleEfficiencyProfiler] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], List[Dict[str, Any]]]:
    rounds = int(fed_cfg.get("num_rounds", 1))
    sample_ratio = float(fed_cfg.get("sample_ratio", fed_cfg.get("client_sample_ratio", 1.0)))
    sample_seed = int(fed_cfg.get("client_sampling_seed", 1111))
    noisy_std = float(fed_cfg.get("noisy_label_std", 0.0))

    local_epochs = int(fed_cfg.get("local_epochs", 1))
    lr = float(fed_cfg.get("local_lr", 1e-3))
    wd = float(fed_cfg.get("local_weight_decay", 0.0))

    default_rho = float(admm_cfg.get("default_rho", 1.0))
    use_model_confidence = bool(admm_cfg.get("use_model_confidence", True))
    val_max_batches = int(admm_cfg.get("val_max_batches", 1))

    if hasattr(template_model, "get_shared_state"):
        init_shared_state = template_model.get_shared_state()
    elif hasattr(template_model, "get_shared_state_dict"):
        init_shared_state = template_model.get_shared_state_dict()
    else:
        init_shared_state = template_model.state_dict()

    server = ADMMServer(
        init_shared_state=init_shared_state,
        client_ids=client_ids,
        default_rho=default_rho,
    )

    personalized_states: Dict[int, Dict[str, torch.Tensor]] = {cid: {} for cid in client_ids}
    history: List[Dict[str, Any]] = []

    def task_loss_fn(model: nn.Module, batch: Mapping[str, Any]) -> torch.Tensor:
        text, audio, vision, labels = _prepare_batch(
            batch=batch,
            device=device,
            train_mode=train_mode,
            noisy_label_std=0.0,
        )
        output = model(text, audio, vision)
        preds = _extract_prediction(output)
        return criterion(preds, labels)

    def confidence_fn(model: nn.Module, batch: Mapping[str, Any]) -> float:
        with torch.no_grad():
            text, audio, vision, labels = _prepare_batch(
                batch=batch,
                device=device,
                train_mode=train_mode,
                noisy_label_std=0.0,
            )
            outputs = model(text, audio, vision)
            preds = _extract_prediction(outputs)
            return _proxy_batch_confidence(
                outputs,
                preds,
                labels,
                train_mode,
                use_model_confidence=use_model_confidence,
            )

    for round_idx in range(1, rounds + 1):
        if profiler is not None:
            profiler.begin_round(round_idx)

        selected = _sample_clients(client_ids, sample_ratio, sample_seed, round_idx)
        uploads: Dict[int, Dict[str, torch.Tensor]] = {}
        metrics: Dict[int, Dict[str, float]] = {}
        client_logs: Dict[int, Dict[str, float]] = {}

        round_upload_params = 0
        round_download_params = 0
        round_valid_values: List[float] = []

        z_state_round = server.get_z_state()
        z_numel = _state_numel(z_state_round)

        for cid in selected:
            local_model = copy.deepcopy(template_model).to(device)

            p_state = personalized_states.get(cid, {})
            if p_state:
                if hasattr(local_model, "load_personalized_state"):
                    local_model.load_personalized_state(p_state, strict=False)
                elif hasattr(local_model, "load_personalized_state_dict"):
                    local_model.load_personalized_state_dict(p_state)

            y_state = server.get_dual_state(cid)
            round_download_params += int(z_numel + _state_numel(y_state))

            client = ADMMClient(
                client_id=cid,
                local_epochs=local_epochs,
                learning_rate=lr,
                weight_decay=wd,
                device=device,
            )

            result = client.train(
                model=local_model,
                dataloader=client_train_loaders[cid],
                task_loss_fn=task_loss_fn,
                z_state=z_state_round,
                y_state=y_state,
                rho_i=float(server.rho_dict[cid]),
                confidence_fn=confidence_fn,
                val_dataloader=client_valid_loaders[cid],
                val_loss_fn=task_loss_fn,
                val_max_batches=val_max_batches,
            )

            uploads[cid] = result.shared_state
            personalized_states[cid] = result.personalized_state
            round_upload_params += _state_numel(result.shared_state)

            val_result = _evaluate_loader(
                model=local_model,
                dataloader=client_valid_loaders[cid],
                device=device,
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
                max_batches=val_max_batches,
            )
            val_primary = float(val_result.get(primary_metric, float("nan")))
            if math.isfinite(val_primary):
                round_valid_values.append(val_primary)

            metrics[cid] = {
                "avg_confidence": float(result.avg_confidence if result.avg_confidence is not None else 0.5),
                "val_loss": float(result.val_loss if result.val_loss is not None else 0.0),
                "val_primary_metric": val_primary,
            }
            client_logs[cid] = {
                "avg_task_loss": float(result.avg_task_loss),
                "avg_aug_loss": float(result.avg_aug_loss),
                "primal_residual": float(result.primal_residual),
                "rho": float(result.rho_i),
                "val_loss": float(val_result.get("Loss", 0.0)),
                "val_primary_metric": val_primary,
            }

        reliability_cfg = admm_cfg.get("reliability", None)
        summary = server.apply_round(
            client_shared_states=uploads,
            client_metrics=metrics,
            reliability_cfg=reliability_cfg,
        )

        logger.info(
            "[up_admm_lite] round=%d selected=%s primal_residual=%.6f",
            round_idx,
            selected,
            float(summary.mean_primal_residual),
        )

        round_val_metric = _finite_mean(round_valid_values)
        round_efficiency = None
        if profiler is not None:
            round_efficiency = profiler.end_round(
                communication_upload_params=round_upload_params,
                communication_download_params=round_download_params,
                validation_primary_metric=round_val_metric,
            )

        history.append(
            {
                "round": round_idx,
                "selected_clients": selected,
                "mean_primal_residual": float(summary.mean_primal_residual),
                "mean_dual_residual": float(summary.mean_dual_residual),
                "z_shift_l2": float(summary.z_shift_l2),
                "rho_update_info": summary.rho_update_info,
                "rho_snapshot": {int(cid): float(server.rho_dict[int(cid)]) for cid in selected},
                "client_logs": client_logs,
                "round_valid_primary_metric": round_val_metric,
                "efficiency": round_efficiency,
            }
        )

    final_shared_state = server.get_z_state()
    return final_shared_state, personalized_states, history

def main() -> None:
    cli = parse_args()
    cfg = load_yaml(cli.config)

    if cli.output_root:
        cfg.setdefault("runtime", {})["output_root"] = str(cli.output_root)
    if cli.set:
        _apply_cli_overrides(cfg, cli.set)
    if cli.baseline:
        cfg.setdefault("experiment", {})["baseline"] = str(cli.baseline)

    ablation_meta = _apply_ablation_profile(cfg)

    # Keep explicit CLI baseline as highest-priority override.
    if cli.baseline:
        cfg.setdefault("experiment", {})["baseline"] = str(cli.baseline)

    exp_cfg = cfg.get("experiment", {})
    fed_cfg = cfg.get("federated", {})
    eval_cfg = cfg.get("evaluation", {})
    algo_cfg = cfg.get("algorithms", {})
    run_cfg = cfg.get("runtime", {})
    mmsa_overrides = cfg.get("mmsa_overrides", {})
    analysis_cfg = cfg.get("analysis", {}) if isinstance(cfg.get("analysis", {}), dict) else {}

    baseline = str(exp_cfg.get("baseline", "fedavg")).strip().lower()
    if baseline not in BASELINE_CHOICES:
        raise ValueError(f"Unsupported baseline: {baseline}. Choices={sorted(BASELINE_CHOICES)}")

    model_name = str(exp_cfg.get("model_name", "lf_dnn")).lower()
    dataset_name = str(exp_cfg.get("dataset_name", "mosi")).lower()
    train_mode = str(exp_cfg.get("train_mode", "regression")).lower()
    seed = int(exp_cfg.get("seed", 1111))

    args = get_config_regression(model_name, dataset_name)
    args.update(mmsa_overrides)
    args["train_mode"] = train_mode
    args["cur_seed"] = seed

    device_str = str(exp_cfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    args["device"] = torch.device(device_str)
    args["batch_size"] = int(fed_cfg.get("batch_size", args.get("batch_size", 32)))

    ensure_runtime_keys(args)
    setup_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    runtime_paths = _setup_runtime_paths(cfg)
    logger = _build_logger(runtime_paths.log_path, level=str(run_cfg.get("log_level", "INFO")))

    logger.info("run_name=%s", runtime_paths.run_name)
    logger.info("baseline=%s model=%s dataset=%s device=%s", baseline, model_name, dataset_name, device_str)
    if bool(ablation_meta.get("enabled", False)):
        logger.info(
            "ablation profile=%s name=%s",
            str(ablation_meta.get("profile", "")),
            str(ablation_meta.get("name", "")),
        )

    runtime_paths.config_snapshot_path.write_text(
        json.dumps(_jsonable(cfg), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Loading MMSA dataloaders...")
    dataloaders = MMDataLoader(args, num_workers=int(exp_cfg.get("num_workers", 0)))

    num_clients = int(fed_cfg.get("num_clients", 4))

    partition_result = build_client_partitions(
        train_dataset=dataloaders["train"].dataset,
        num_clients=num_clients,
        partition_mode=str(fed_cfg.get("partition_mode", "iid")),
        seed=int(fed_cfg.get("partition_seed", seed)),
        label_skew_alpha=float(fed_cfg.get("label_skew_alpha", 0.5)),
        label_bins=int(fed_cfg.get("label_bins", 7)),
        modality_base_missing=float(fed_cfg.get("modality_base_missing", 0.0)),
        modality_skew_missing=float(fed_cfg.get("modality_skew_missing", 0.6)),
    )

    client_train_loaders = build_client_dataloaders(
        train_dataset=dataloaders["train"].dataset,
        client_indices=partition_result,
        batch_size=int(fed_cfg.get("batch_size", args["batch_size"])),
        num_workers=int(exp_cfg.get("num_workers", 0)),
        apply_modality_skew=bool(fed_cfg.get("apply_modality_skew", True)),
        modality_seed=int(fed_cfg.get("modality_seed", seed)),
    )

    client_ids = sorted(client_train_loaders.keys())
    if not client_ids:
        raise ValueError("No non-empty client found in partition")

    # Build per-client valid/test loaders with IID split on corresponding split datasets.
    client_valid_loaders = _build_eval_client_loaders(
        dataset=dataloaders["valid"].dataset,
        num_clients=num_clients,
        batch_size=int(fed_cfg.get("batch_size", args["batch_size"])),
        num_workers=int(exp_cfg.get("num_workers", 0)),
        seed=int(eval_cfg.get("valid_partition_seed", seed + 101)),
    )
    client_test_loaders = _build_eval_client_loaders(
        dataset=dataloaders["test"].dataset,
        num_clients=num_clients,
        batch_size=int(fed_cfg.get("batch_size", args["batch_size"])),
        num_workers=int(exp_cfg.get("num_workers", 0)),
        seed=int(eval_cfg.get("test_partition_seed", seed + 202)),
    )

    noisy_clients = _select_noisy_clients(
        client_ids=client_ids,
        noisy_ratio=float(fed_cfg.get("noisy_client_ratio", 0.0)),
        seed=int(fed_cfg.get("noisy_client_seed", seed + 303)),
    )
    logger.info("noisy_clients=%s", sorted(list(noisy_clients)))

    criterion: nn.Module
    if train_mode == "classification":
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.L1Loss()

    metric_fn = MetricsTop(train_mode).getMetics(dataset_name)

    primary_metric = _select_primary_metric(train_mode, eval_cfg.get("primary_metric"))
    higher_is_better = bool(eval_cfg.get("higher_is_better", _is_higher_better_metric(primary_metric)))

    missing_modalities = [str(x).lower() for x in eval_cfg.get("missing_modalities", ["text", "audio", "vision"])]

    template_model = _make_template_model(args, cfg).to(args["device"])
    profiler = SimpleEfficiencyProfiler(method_name=baseline, device=args["device"], logger=logger)

    history: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {}
    per_client_test: Dict[int, Dict[str, float]] = {}
    missing_scores: Dict[str, float] = {}
    local_states: Dict[int, Dict[str, torch.Tensor]] = {}
    global_state: Dict[str, torch.Tensor] = {}
    global_shared_state: Dict[str, torch.Tensor] = {}
    personal_states: Dict[int, Dict[str, torch.Tensor]] = {}

    mechanism_enabled = bool(analysis_cfg.get("enabled", False))
    model_context: Dict[str, Any] = {
        "mode": "",
        "use_model_confidence": bool(fed_cfg.get("use_model_confidence", True)),
    }
    if mechanism_enabled:
        logger.info("mechanism analysis enabled: %s", analysis_cfg)

    if baseline == "local_only":
        local_states, history = _run_local_only(
            template_model=template_model,
            client_ids=client_ids,
            client_train_loaders=client_train_loaders,
            client_test_loaders=client_test_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            fed_cfg=fed_cfg,
            eval_cfg=eval_cfg,
            noisy_clients=noisy_clients,
            logger=logger,
            primary_metric=primary_metric,
            profiler=profiler,
        )

        model_context = {
            "mode": "local_only",
            "local_states": local_states,
            "use_model_confidence": bool(fed_cfg.get("use_model_confidence", True)),
        }

        for cid in client_ids:
            model = copy.deepcopy(template_model).to(args["device"])
            model.load_state_dict(local_states[cid], strict=False)
            per_client_test[cid] = _evaluate_loader(
                model=model,
                dataloader=client_test_loaders[cid],
                device=args["device"],
                train_mode=train_mode,
                criterion=criterion,
                metric_fn=metric_fn,
            )

        for modality in missing_modalities:
            vals = []
            for cid in client_ids:
                model = copy.deepcopy(template_model).to(args["device"])
                model.load_state_dict(local_states[cid], strict=False)
                metric = _evaluate_loader(
                    model=model,
                    dataloader=client_test_loaders[cid],
                    device=args["device"],
                    train_mode=train_mode,
                    criterion=criterion,
                    metric_fn=metric_fn,
                    modality_drop=modality,
                )
                if primary_metric in metric:
                    vals.append(float(metric[primary_metric]))
            if vals:
                missing_scores[modality] = float(np.mean(vals))

        if bool(run_cfg.get("save_checkpoints", True)):
            for cid in client_ids:
                torch.save(local_states[cid], runtime_paths.checkpoint_dir / f"local_client{cid:03d}.pt")

    elif baseline in {"fedavg", "fedprox", "reliability_weighted_fedavg"}:
        global_state, history, last_rel = _run_fedavg_family(
            baseline=baseline,
            template_model=template_model,
            client_ids=client_ids,
            client_train_loaders=client_train_loaders,
            client_valid_loaders=client_valid_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            fed_cfg=fed_cfg,
            algo_cfg=algo_cfg.get(baseline, {}),
            noisy_clients=noisy_clients,
            logger=logger,
            primary_metric=primary_metric,
            profiler=profiler,
        )

        model_context = {
            "mode": "global",
            "global_state": global_state,
            "use_model_confidence": bool(algo_cfg.get(baseline, {}).get("use_model_confidence", True)),
        }

        global_model = copy.deepcopy(template_model).to(args["device"])
        global_model.load_state_dict(global_state, strict=False)
        per_client_test, missing_scores = _evaluate_global_per_client(
            global_model=global_model,
            client_test_loaders=client_test_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            primary_metric=primary_metric,
            missing_modalities=missing_modalities,
        )

        if bool(run_cfg.get("save_checkpoints", True)):
            torch.save(global_state, runtime_paths.checkpoint_dir / "global_final.pt")

        if baseline == "reliability_weighted_fedavg":
            summary["reliability_last_round"] = last_rel

    elif baseline == "ditto":
        global_state, personal_states, history = _run_ditto(
            template_model=template_model,
            client_ids=client_ids,
            client_train_loaders=client_train_loaders,
            client_valid_loaders=client_valid_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            fed_cfg=fed_cfg,
            algo_cfg=algo_cfg.get("ditto", {}),
            noisy_clients=noisy_clients,
            logger=logger,
            primary_metric=primary_metric,
            profiler=profiler,
        )

        model_context = {
            "mode": "personalized",
            "shared_state": global_state,
            "personalized_states": personal_states,
            "use_model_confidence": bool(fed_cfg.get("use_model_confidence", True)),
        }

        per_client_test, missing_scores = _evaluate_personalized_states(
            template_model=template_model,
            shared_state=global_state,
            client_personalized_states=personal_states,
            client_test_loaders=client_test_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            primary_metric=primary_metric,
            missing_modalities=missing_modalities,
        )

        if bool(run_cfg.get("save_checkpoints", True)):
            torch.save(global_state, runtime_paths.checkpoint_dir / "ditto_global_final.pt")
            if bool(run_cfg.get("save_personalized_checkpoints", True)):
                for cid, state in personal_states.items():
                    torch.save(state, runtime_paths.checkpoint_dir / f"ditto_personal_client{cid:03d}.pt")

    elif baseline == "up_admm_lite":
        global_shared_state, personal_states, history = _run_up_admm_lite(
            template_model=template_model,
            client_ids=client_ids,
            client_train_loaders=client_train_loaders,
            client_valid_loaders=client_valid_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            fed_cfg=fed_cfg,
            admm_cfg=algo_cfg.get("up_admm_lite", {}),
            noisy_clients=noisy_clients,
            logger=logger,
            primary_metric=primary_metric,
            profiler=profiler,
        )

        model_context = {
            "mode": "personalized",
            "shared_state": global_shared_state,
            "personalized_states": personal_states,
            "use_model_confidence": bool(algo_cfg.get("up_admm_lite", {}).get("use_model_confidence", True)),
        }

        per_client_test, missing_scores = _evaluate_personalized_states(
            template_model=template_model,
            shared_state=global_shared_state,
            client_personalized_states=personal_states,
            client_test_loaders=client_test_loaders,
            device=args["device"],
            train_mode=train_mode,
            criterion=criterion,
            metric_fn=metric_fn,
            primary_metric=primary_metric,
            missing_modalities=missing_modalities,
        )

        if bool(run_cfg.get("save_checkpoints", True)):
            torch.save(global_shared_state, runtime_paths.checkpoint_dir / "up_admm_shared_final.pt")
            if bool(run_cfg.get("save_personalized_checkpoints", True)):
                for cid, state in personal_states.items():
                    torch.save(state, runtime_paths.checkpoint_dir / f"up_admm_personal_client{cid:03d}.pt")

    else:
        raise RuntimeError(f"Unhandled baseline: {baseline}")

    extra_params = 0
    if baseline == "ditto":
        extra_params = int(sum(_state_numel(state) for state in personal_states.values()))
    elif baseline == "up_admm_lite":
        shared_numel = _state_numel(global_shared_state)
        personalized_numel = int(sum(_state_numel(state) for state in personal_states.values()))
        extra_params = int(personalized_numel + int(num_clients) * shared_numel)

    profiler.set_extra_params(extra_params)
    efficiency_profile = profiler.build_summary(primary_metric=primary_metric, higher_is_better=higher_is_better)
    logger.info(
        "[profiler][%s] total_time=%.3fs total_comm=%d extra_params=%d best_val_round=%d",
        baseline,
        float(efficiency_profile.get("total_train_time_sec", float("nan"))),
        int(efficiency_profile.get("total_communication_params", 0)),
        int(efficiency_profile.get("extra_params", 0)),
        int(efficiency_profile.get("best_validation_round", 0)),
    )

    summary_metrics = _compute_summary_metrics(
        per_client_metrics=per_client_test,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        noisy_clients=noisy_clients,
        missing_modality_scores=missing_scores,
    )

    mechanism_meta = _export_mechanism_analysis(
        enabled=mechanism_enabled,
        baseline=baseline,
        runtime_paths=runtime_paths,
        analysis_cfg=analysis_cfg,
        train_mode=train_mode,
        primary_metric=primary_metric,
        higher_is_better=higher_is_better,
        template_model=template_model,
        device=args["device"],
        client_valid_loaders=client_valid_loaders,
        client_test_loaders=client_test_loaders,
        per_client_test=per_client_test,
        history=history,
        model_context=model_context,
    )

    final_payload = {
        "run_name": runtime_paths.run_name,
        "baseline": baseline,
        "ablation": dict(ablation_meta),
        "primary_metric": primary_metric,
        "higher_is_better": higher_is_better,
        "summary": summary_metrics,
        "missing_modality_breakdown": missing_scores,
        "per_client_test": per_client_test,
        "noisy_clients": sorted(list(noisy_clients)),
        "paths": {
            "run_dir": str(runtime_paths.run_dir),
            "log_path": str(runtime_paths.log_path),
            "checkpoint_dir": str(runtime_paths.checkpoint_dir),
        },
        "mechanism_analysis": mechanism_meta,
        "efficiency": efficiency_profile,
    }
    final_payload.update(summary)

    ablation_profile = str(ablation_meta.get("profile", "")) if bool(ablation_meta.get("enabled", False)) else ""
    ablation_name = str(ablation_meta.get("name", "")) if bool(ablation_meta.get("enabled", False)) else ""
    method_ablation = ablation_name if ablation_name else str(baseline)

    sample_ratio = float(fed_cfg.get("sample_ratio", fed_cfg.get("client_sample_ratio", 1.0)))
    record_row = {
        "run_name": runtime_paths.run_name,
        "seed": int(seed),
        "dataset": str(dataset_name),
        "partition_mode": str(fed_cfg.get("partition_mode", "iid")),
        "num_clients": int(num_clients),
        "sample_ratio": float(sample_ratio),
        "local_epochs": int(fed_cfg.get("local_epochs", 1)),
        "method_name": str(baseline),
        "ablation_profile": ablation_profile,
        "ablation_name": ablation_name,
        "method_ablation": method_ablation,
        "primary_metric": str(primary_metric),
        "average_test_metric": float(summary_metrics.get("average_test_metric", float("nan"))),
        "worst_client_metric": float(summary_metrics.get("worst_client_metric", float("nan"))),
        "missing_modality_metric": float(summary_metrics.get("missing_modality_metric", float("nan"))),
        "noisy_client_robustness_metric": float(summary_metrics.get("noisy_client_robustness_metric", float("nan"))),
        "total_train_time_sec": float(efficiency_profile.get("total_train_time_sec", float("nan"))),
        "avg_round_train_time_sec": float(efficiency_profile.get("avg_round_train_time_sec", float("nan"))),
        "avg_round_communication_params": float(efficiency_profile.get("avg_round_communication_params", float("nan"))),
        "total_communication_params": float(efficiency_profile.get("total_communication_params", float("nan"))),
        "extra_params": float(efficiency_profile.get("extra_params", float("nan"))),
        "gpu_peak_memory_bytes": float(efficiency_profile.get("gpu_peak_memory_bytes", float("nan"))) if efficiency_profile.get("gpu_peak_memory_bytes") is not None else float("nan"),
        "rounds_to_best_val": int(efficiency_profile.get("rounds_to_best_val", 0)),
        "best_validation_metric": float(efficiency_profile.get("best_validation_metric", float("nan"))),
        "run_dir": str(runtime_paths.run_dir),
        "summary_json": str(runtime_paths.metrics_path),
    }
    final_payload["record"] = record_row

    per_run_csv = runtime_paths.metrics_path.parent / "summary_row.csv"
    _write_single_row_csv(per_run_csv, record_row, SUMMARY_ROW_FIELDS)

    global_summary_csv = Path(
        run_cfg.get(
            "summary_csv_path",
            str(Path(run_cfg.get("output_root", "results/fed_runs")) / "summary_rows.csv"),
        )
    )
    _append_row_csv(global_summary_csv, record_row, SUMMARY_ROW_FIELDS)

    runtime_paths.metrics_path.write_text(
        json.dumps(_jsonable(final_payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    runtime_paths.history_path.write_text(
        json.dumps(_jsonable(history), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Summary saved to %s", runtime_paths.metrics_path)
    logger.info("History saved to %s", runtime_paths.history_path)

    print("\n===== Federated Experiment Summary =====")
    print(json.dumps(_jsonable(final_payload["summary"]), indent=2, ensure_ascii=False))
    print(f"run_dir: {runtime_paths.run_dir}")


if __name__ == "__main__":
    main()
