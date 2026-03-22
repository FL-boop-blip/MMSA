"""Minimal FedAvg trainer for single-machine MMSA simulation.

This module intentionally avoids touching the original MMSA single-machine trainers.
"""

import copy
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm

from MMSA.utils import MetricsTop, dict_to_str
from federated import (
    FedAvgSimulationPlan,
    build_client_dataloaders,
    fedavg_aggregate_state_dict,
)

logger = logging.getLogger("MMSA.FedAvg")


class FedAvgTrainer:
    """A lightweight federated loop: partition -> local train -> aggregate -> evaluate."""

    def __init__(self, args, fed_cfg: Dict):
        self.args = args
        self.fed_cfg = fed_cfg

        self.num_rounds = int(fed_cfg.get("num_rounds", 5))
        self.local_epochs = int(fed_cfg.get("local_epochs", 1))
        self.local_lr = float(fed_cfg.get("local_lr", getattr(args, "learning_rate", 1e-3)))
        self.local_weight_decay = float(
            fed_cfg.get("local_weight_decay", getattr(args, "weight_decay", 0.0))
        )
        self.local_batch_size = int(fed_cfg.get("batch_size", getattr(args, "batch_size", 32)))
        self.client_sample_ratio = float(fed_cfg.get("client_sample_ratio", 1.0))
        self.client_sampling_seed = int(fed_cfg.get("client_sampling_seed", 1111))
        self.eval_split = str(fed_cfg.get("eval_split", "test")).lower()

        self.criterion = (
            nn.L1Loss() if args.train_mode == "regression" else nn.CrossEntropyLoss()
        )
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)
        self.key_eval = fed_cfg.get("key_eval", getattr(args, "KeyEval", "Loss"))
        self.best_mode = "min" if self.key_eval in ["Loss"] else "max"

    @staticmethod
    def _clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in state_dict.items()}

    def _prepare_batch(self, batch_data):
        vision = batch_data["vision"].to(self.args.device)
        audio = batch_data["audio"].to(self.args.device)
        text = batch_data["text"].to(self.args.device)
        labels = batch_data["labels"]["M"].to(self.args.device)

        if self.args.train_mode == "classification":
            labels = labels.view(-1).long()
        else:
            labels = labels.view(-1, 1)

        return text, audio, vision, labels

    def _local_train(self, model: torch.nn.Module, local_loader) -> float:
        if len(local_loader) == 0:
            return 0.0

        optimizer = optim.Adam(
            model.parameters(),
            lr=self.local_lr,
            weight_decay=self.local_weight_decay,
        )

        model.train()
        running_loss = 0.0
        steps = 0

        for _ in range(self.local_epochs):
            with tqdm(local_loader, leave=False) as td:
                for batch_data in td:
                    text, audio, vision, labels = self._prepare_batch(batch_data)

                    # Some MMSA backbones contain BatchNorm layers that require batch_size > 1.
                    if text.size(0) < 2:
                        continue

                    optimizer.zero_grad()
                    outputs = model(text, audio, vision)
                    preds = outputs["M"] if isinstance(outputs, dict) else outputs
                    loss = self.criterion(preds, labels)
                    loss.backward()
                    optimizer.step()

                    running_loss += float(loss.item())
                    steps += 1

        return running_loss / float(max(steps, 1))

    def _evaluate(self, model: torch.nn.Module, dataloader, mode: str) -> Dict[str, float]:
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        with torch.no_grad():
            with tqdm(dataloader, leave=False) as td:
                for batch_data in td:
                    text, audio, vision, labels = self._prepare_batch(batch_data)
                    outputs = model(text, audio, vision)
                    preds = outputs["M"] if isinstance(outputs, dict) else outputs

                    loss = self.criterion(preds, labels)
                    eval_loss += float(loss.item())
                    y_pred.append(preds.cpu())
                    y_true.append(labels.cpu())

        pred, true = torch.cat(y_pred), torch.cat(y_true)
        result = self.metrics(pred, true)
        result["Loss"] = round(eval_loss / float(max(len(dataloader), 1)), 4)
        logger.info("%s >> %s", mode, dict_to_str(result))
        return result

    def _is_better(self, current: float, best: float) -> bool:
        if self.best_mode == "min":
            return current <= (best - 1e-6)
        return current >= (best + 1e-6)

    def train(
        self,
        global_model: torch.nn.Module,
        dataloaders: Dict,
        client_indices: Dict[int, List[int]],
    ) -> Dict:
        """Run the minimal FedAvg pipeline end-to-end."""
        client_loaders = build_client_dataloaders(
            train_dataset=dataloaders["train"].dataset,
            client_indices=client_indices,
            batch_size=self.local_batch_size,
            num_workers=int(self.fed_cfg.get("num_workers", 0)),
        )

        simulation = FedAvgSimulationPlan(
            client_indices=client_indices,
            client_sample_ratio=self.client_sample_ratio,
            seed=self.client_sampling_seed,
        )

        best_valid = 1e8 if self.best_mode == "min" else -1e8
        best_state = self._clone_state_dict(global_model.state_dict())
        history = []

        for round_idx in range(1, self.num_rounds + 1):
            selected_clients = simulation.sample_clients(round_idx)

            local_states = []
            local_sample_counts = []
            local_losses = []

            for cid in selected_clients:
                local_model = copy.deepcopy(global_model).to(self.args.device)
                local_loss = self._local_train(local_model, client_loaders[cid])

                local_states.append(self._clone_state_dict(local_model.state_dict()))
                local_sample_counts.append(len(client_indices[cid]))
                local_losses.append(local_loss)

            aggregated_state = fedavg_aggregate_state_dict(local_states, local_sample_counts)
            global_model.load_state_dict(aggregated_state, strict=True)

            valid_result = self._evaluate(global_model, dataloaders["valid"], mode=f"ROUND-{round_idx}-VAL")
            current_score = float(valid_result[self.key_eval])
            avg_local_loss = float(np.mean(local_losses)) if local_losses else 0.0

            history.append(
                {
                    "round": round_idx,
                    "selected_clients": selected_clients,
                    "avg_local_loss": round(avg_local_loss, 6),
                    "valid": valid_result,
                }
            )

            if self._is_better(current_score, best_valid):
                best_valid = current_score
                best_state = self._clone_state_dict(global_model.state_dict())

            logger.info(
                "Round %d/%d | selected=%s | avg_local_loss=%.4f | %s=%.4f",
                round_idx,
                self.num_rounds,
                selected_clients,
                avg_local_loss,
                self.key_eval,
                current_score,
            )

        # Load best global checkpoint before final evaluation.
        global_model.load_state_dict(best_state, strict=True)

        if self.eval_split not in dataloaders:
            raise ValueError(f"Unknown eval_split: {self.eval_split}")
        final_result = self._evaluate(
            global_model,
            dataloaders[self.eval_split],
            mode=f"FINAL-{self.eval_split.upper()}",
        )

        save_path = self.fed_cfg.get("save_path", "")
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(best_state, save_path)
            logger.info("Saved best global checkpoint to %s", save_path)

        return {
            "best_valid": best_valid,
            "final": final_result,
            "history": history,
        }
