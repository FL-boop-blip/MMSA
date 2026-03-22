"""Standalone FedAvg entrypoint for an MMSA-style repository.

Design goals:
- Reuse original MMSA data loader and model factory.
- Keep original single-machine training path unchanged.
- Provide an easily extensible federated simulation baseline.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure repo-root local packages (federated/, models_fed/, trainers_fed/) are importable
# when this script is executed as `python experiments/run_fedavg_mmsa.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MMSA.config import get_config_regression
from MMSA.data_loader import MMDataLoader
from MMSA.utils import setup_seed
from federated import build_iid_client_indices
from models_fed import build_mmsa_backbone
from trainers_fed import FedAvgTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Run minimal FedAvg on MMSA backbone")
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/fed_configs/fedavg_mmsa_minimal.yaml",
        help="Path to yaml config file",
    )
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with `pip install pyyaml`.") from exc

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_runtime_keys(args):
    """Fill fields expected by original MMSA data loader/runtime."""
    args["custom_feature"] = args.get("custom_feature", "")
    args["feature_T"] = args.get("feature_T", "")
    args["feature_A"] = args.get("feature_A", "")
    args["feature_V"] = args.get("feature_V", "")
    args["train_mode"] = args.get("train_mode", "regression")
    args["cur_seed"] = args.get("cur_seed", 1)
    return args


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def main():
    cli_args = parse_args()
    cfg = load_yaml(cli_args.config)

    exp_cfg = cfg.get("experiment", {})
    fed_cfg = cfg.get("federated", {})
    override_cfg = cfg.get("mmsa_overrides", {})

    model_name = str(exp_cfg.get("model_name", "lf_dnn")).lower()
    dataset_name = str(exp_cfg.get("dataset_name", "mosi")).lower()

    args = get_config_regression(model_name, dataset_name)
    args.update(override_cfg)

    args["train_mode"] = str(exp_cfg.get("train_mode", args.get("train_mode", "regression")))
    args["cur_seed"] = int(exp_cfg.get("seed", 1111))

    device_str = str(exp_cfg.get("device", "cuda:0" if torch.cuda.is_available() else "cpu"))
    args["device"] = torch.device(device_str)

    # Keep this save path separate from original MMSA run flow.
    args["model_save_path"] = Path(fed_cfg.get("save_path", "results/fedavg_mmsa_best.pth"))

    ensure_runtime_keys(args)
    setup_seed(int(exp_cfg.get("seed", 1111)))

    logging.basicConfig(level=logging.INFO, format="%(name)s - %(message)s")
    logger = logging.getLogger("MMSA.FedAvg.Runner")
    logger.info("Loading dataloaders with original MMDataLoader...")

    dataloaders = MMDataLoader(args, num_workers=int(exp_cfg.get("num_workers", 0)))

    num_clients = int(fed_cfg.get("num_clients", 4))
    client_indices = build_iid_client_indices(
        num_samples=len(dataloaders["train"].dataset),
        num_clients=num_clients,
        seed=int(fed_cfg.get("partition_seed", 1111)),
    )

    logger.info("Building global model via original AMIO...")
    global_model = build_mmsa_backbone(args)

    logger.info("Starting minimal FedAvg simulation...")
    trainer = FedAvgTrainer(args, fed_cfg)
    result = trainer.train(global_model, dataloaders, client_indices)

    print("\\n===== FedAvg MMSA Result =====")
    print(json.dumps(_jsonable(result["final"]), indent=2))


if __name__ == "__main__":
    main()
