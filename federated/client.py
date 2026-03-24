"""ADMM client-side local training for shared + personalized parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import torch
import torch.nn as nn
from torch import optim

from .admm import (
    TensorState,
    augmented_lagrangian_term,
    clone_state_dict,
    ensure_dual_state,
    get_model_personalized_state,
    get_model_shared_state,
    iter_shared_named_parameters,
    load_model_shared_state,
    primal_residual_l2,
)
from .reliability import compute_avg_confidence


@dataclass
class ADMMClientResult:
    client_id: int
    shared_state: TensorState
    personalized_state: TensorState
    dual_state: TensorState
    rho_i: float
    avg_task_loss: float
    avg_aug_loss: float
    avg_total_loss: float
    primal_residual: float
    num_samples: int
    avg_confidence: Optional[float] = None
    val_loss: Optional[float] = None
    update_cosine_similarity: Optional[float] = None


class ADMMClient:
    """One client local optimizer for ADMM-style personalized FL.

    Local objective per mini-batch:
        F_i(w_i, p_i) + <y_i, w_i - z> + rho_i / 2 * ||w_i - z||^2

    The caller provides ``task_loss_fn`` to compute F_i from model/batch.
    """

    def __init__(
        self,
        client_id: int,
        local_epochs: int = 1,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.0,
        device: Optional[torch.device] = None,
    ):
        self.client_id = int(client_id)
        self.local_epochs = int(local_epochs)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = float(max_grad_norm)
        self.device = device

    @staticmethod
    def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
        if isinstance(batch, dict):
            return {k: ADMMClient._move_batch_to_device(v, device) for k, v in batch.items()}
        if isinstance(batch, (list, tuple)):
            t = [ADMMClient._move_batch_to_device(v, device) for v in batch]
            return type(batch)(t)
        if torch.is_tensor(batch):
            return batch.to(device)
        return batch

    @staticmethod
    def _infer_batch_size(batch: Any) -> int:
        """Best-effort batch size inference for logging/averaging."""
        if torch.is_tensor(batch):
            return int(batch.size(0)) if batch.ndim > 0 else 1

        if isinstance(batch, dict):
            if "text" in batch and torch.is_tensor(batch["text"]) and batch["text"].ndim > 0:
                return int(batch["text"].size(0))
            labels = batch.get("labels")
            if isinstance(labels, dict):
                if "M" in labels and torch.is_tensor(labels["M"]) and labels["M"].ndim > 0:
                    return int(labels["M"].size(0))
                for v in labels.values():
                    if torch.is_tensor(v) and v.ndim > 0:
                        return int(v.size(0))
            for v in batch.values():
                if torch.is_tensor(v) and v.ndim > 0:
                    return int(v.size(0))

        if isinstance(batch, (list, tuple)):
            for v in batch:
                if torch.is_tensor(v) and v.ndim > 0:
                    return int(v.size(0))

        return 1

    def _evaluate_validation_loss(
        self,
        model: nn.Module,
        val_dataloader,
        val_loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        val_max_batches: int = 0,
    ) -> Optional[float]:
        """Evaluate a lightweight local validation loss (optional)."""
        if val_dataloader is None or val_loss_fn is None:
            return None

        was_training = model.training
        model.eval()

        total = 0.0
        steps = 0
        with torch.no_grad():
            for batch in val_dataloader:
                batch = self._move_batch_to_device(batch, self.device)
                loss = val_loss_fn(model, batch)
                total += float(loss.detach().item())
                steps += 1

                if val_max_batches > 0 and steps >= int(val_max_batches):
                    break

        if was_training:
            model.train()

        if steps == 0:
            return None
        return total / float(steps)

    def train(
        self,
        model: nn.Module,
        dataloader,
        task_loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        z_state: Mapping[str, torch.Tensor],
        y_state: Optional[Mapping[str, torch.Tensor]],
        rho_i: float,
        optimizer: Optional[optim.Optimizer] = None,
        confidence_fn: Optional[Callable[[nn.Module, Any], Any]] = None,
        val_dataloader=None,
        val_loss_fn: Optional[Callable[[nn.Module, Any], torch.Tensor]] = None,
        val_max_batches: int = 0,
    ) -> ADMMClientResult:
        """Run local ADMM client optimization.

        Inputs:
            model: local model copy with shared + personalized params.
            dataloader: local client dataloader.
            task_loss_fn: computes task loss F_i(model, batch).
            z_state: latest global shared state from server.
            y_state: current client dual state (can be None for first round).
            rho_i: current client ADMM penalty parameter.
            optimizer: optional custom optimizer.
            confidence_fn: optional callback for confidence extraction.
                Expected output examples:
                    - scalar confidence
                    - tensor/list of confidences
                    - dict of modality confidence values
            val_dataloader + val_loss_fn: optional validation loss estimation.

        Outputs:
            ADMMClientResult with updated shared/personalized states and metrics.
        """
        if self.device is None:
            self.device = next(model.parameters()).device

        # Ensure local shared params start from current z.
        load_model_shared_state(model, z_state, strict=False)

        model.train()
        if optimizer is None:
            optimizer = optim.Adam(
                model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )

        z_norm = clone_state_dict(z_state)
        y_norm = ensure_dual_state(y_state, z_norm)

        total_task = 0.0
        total_aug = 0.0
        total = 0.0
        steps = 0
        num_samples = 0

        total_conf_weighted = 0.0
        total_conf_samples = 0

        for _ in range(self.local_epochs):
            for batch in dataloader:
                batch = self._move_batch_to_device(batch, self.device)
                bs = self._infer_batch_size(batch)

                # Some MMSA backbones use BatchNorm and fail on batch_size == 1 in train mode.
                if bs < 2:
                    continue

                optimizer.zero_grad()

                task_loss = task_loss_fn(model, batch)
                aug_loss = augmented_lagrangian_term(
                    shared_named_params=iter_shared_named_parameters(model),
                    z_state=z_norm,
                    y_state=y_norm,
                    rho_i=float(rho_i),
                )

                loss = task_loss + aug_loss
                loss.backward()

                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)

                optimizer.step()

                num_samples += bs
                total_task += float(task_loss.detach().item())
                total_aug += float(aug_loss.detach().item())
                total += float(loss.detach().item())
                steps += 1

                # Optional confidence collection for reliability-aware rho.
                if confidence_fn is not None:
                    with torch.no_grad():
                        conf_raw = confidence_fn(model, batch)
                    conf_val = compute_avg_confidence(conf_raw, default=0.5)
                    total_conf_weighted += float(conf_val) * float(bs)
                    total_conf_samples += int(bs)

        shared_state = get_model_shared_state(model)
        personalized_state = get_model_personalized_state(model)
        residual = primal_residual_l2(shared_state, z_norm)

        avg_task = total_task / max(steps, 1)
        avg_aug = total_aug / max(steps, 1)
        avg_total = total / max(steps, 1)

        avg_conf: Optional[float]
        if total_conf_samples > 0:
            avg_conf = total_conf_weighted / float(total_conf_samples)
        else:
            avg_conf = None

        val_loss = self._evaluate_validation_loss(
            model=model,
            val_dataloader=val_dataloader,
            val_loss_fn=val_loss_fn,
            val_max_batches=val_max_batches,
        )

        return ADMMClientResult(
            client_id=self.client_id,
            shared_state=shared_state,
            personalized_state=personalized_state,
            dual_state=clone_state_dict(y_norm),
            rho_i=float(rho_i),
            avg_task_loss=avg_task,
            avg_aug_loss=avg_aug,
            avg_total_loss=avg_total,
            primal_residual=residual,
            num_samples=int(num_samples),
            avg_confidence=avg_conf,
            val_loss=val_loss,
            update_cosine_similarity=None,
        )
