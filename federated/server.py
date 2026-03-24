"""ADMM server-side updates for shared variable z and dual variables y_i."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Optional

import torch

from .admm import (
    TensorState,
    add_state_dict,
    clone_state_dict,
    div_state_dict,
    ensure_dual_state,
    primal_residual_l2,
    scale_state_dict,
    state_dict_l2_sq,
    sub_state_dict,
    zeros_like_state_dict,
)
from .reliability import (
    compute_avg_confidence,
    compute_update_cosine_similarity,
    estimate_reliability,
    update_rho,
    update_rho_with_ema,
)


def update_global_z(
    client_shared_states: Mapping[int, Mapping[str, torch.Tensor]],
    dual_states: Mapping[int, Mapping[str, torch.Tensor]],
    rho_dict: Mapping[int, float],
) -> TensorState:
    """ADMM server z-update:

        z = (sum_i (rho_i * w_i + y_i)) / (sum_i rho_i)

    Args:
        client_shared_states: uploaded w_i from participating clients.
        dual_states: current y_i for participating clients.
        rho_dict: rho_i for participating clients.
    """
    if not client_shared_states:
        raise ValueError("client_shared_states must not be empty")

    client_ids = list(client_shared_states.keys())
    ref_state = client_shared_states[client_ids[0]]
    numer = zeros_like_state_dict(ref_state)
    denom = 0.0

    for cid in client_ids:
        rho_i = float(rho_dict[cid])
        w_i = client_shared_states[cid]
        y_i = dual_states[cid]

        numer = add_state_dict(numer, add_state_dict(scale_state_dict(w_i, rho_i), y_i))
        denom += rho_i

    if denom <= 0:
        raise ValueError("sum_i rho_i must be positive")

    return div_state_dict(numer, denom)


def update_dual_y(
    y_i: Mapping[str, torch.Tensor],
    w_i: Mapping[str, torch.Tensor],
    z_new: Mapping[str, torch.Tensor],
    rho_i: float,
) -> TensorState:
    """ADMM dual update:

        y_i = y_i + rho_i * (w_i - z)
    """
    diff = sub_state_dict(w_i, z_new)
    return add_state_dict(y_i, scale_state_dict(diff, float(rho_i)))


@dataclass
class ADMMRoundSummary:
    z_state: TensorState
    mean_primal_residual: float
    mean_dual_residual: float = 0.0
    z_shift_l2: float = 0.0
    rho_update_info: Optional[Dict[int, Dict[str, float]]] = None


class ADMMServer:
    """Stateful ADMM server.

    Maintains:
    - global shared state z
    - client dual states y_i
    - client-specific rho_i

    ``rho_i`` is a dict by design so reliability-aware updates can be plugged in.
    """

    def __init__(
        self,
        init_shared_state: Mapping[str, torch.Tensor],
        client_ids: Iterable[int],
        default_rho: float = 1.0,
    ):
        self.z_state: TensorState = clone_state_dict(init_shared_state)
        self.dual_states: Dict[int, TensorState] = {
            int(cid): zeros_like_state_dict(self.z_state) for cid in client_ids
        }

        # Current rho used by ADMM updates.
        self.rho_dict: Dict[int, float] = {int(cid): float(default_rho) for cid in client_ids}
        # Base rho for adaptive rule rho_i = rho0 * (1 + eta * r_i).
        self.rho_base_dict: Dict[int, float] = {int(cid): float(default_rho) for cid in client_ids}

    def get_z_state(self) -> TensorState:
        return clone_state_dict(self.z_state)

    def get_dual_state(self, client_id: int) -> TensorState:
        cid = int(client_id)
        if cid not in self.dual_states:
            self.dual_states[cid] = zeros_like_state_dict(self.z_state)
            self.rho_dict.setdefault(cid, 1.0)
            self.rho_base_dict.setdefault(cid, self.rho_dict[cid])
        return clone_state_dict(self.dual_states[cid])

    def set_rho(self, client_id: int, rho_i: float, update_base: bool = False) -> None:
        """Manually set client rho.

        Args:
            update_base: if True, also update rho0 base used in adaptive mode.
        """
        cid = int(client_id)
        rho_val = float(rho_i)
        self.rho_dict[cid] = rho_val
        if update_base:
            self.rho_base_dict[cid] = rho_val

    def adapt_rho(
        self,
        client_shared_states: Mapping[int, Mapping[str, torch.Tensor]],
        client_metrics: Optional[Mapping[int, Mapping[str, float]]] = None,
        mode: str = "full",
        beta1: float = 1.0,
        beta2: float = 1.0,
        beta3: float = 1.0,
        eta: float = 0.5,
        rho0: Optional[float] = None,
        rho_min: float = 1e-3,
        rho_max: float = 10.0,
        use_ema: bool = True,
        ema_decay: float = 0.9,
    ) -> Dict[int, Dict[str, float]]:
        """Reliability-aware adaptive rho update.

        This method is rule-based and supports ablations:
        - mode="fixed"
        - mode="confidence_only"
        - mode="full" (confidence + val_loss + cosine)

        Args:
            client_shared_states: current round uploaded shared params w_i.
            client_metrics: per-client metrics dict with optional keys:
                - "avg_confidence"
                - "val_loss"
                - "cosine_similarity" (if not provided, computed from updates)
            rho0: optional global base rho. If None, each client uses self.rho_base_dict[cid].
            use_ema: whether to smooth rho with EMA.

        Returns:
            Dict[cid, info] with reliability features and final rho.
        """
        if not client_shared_states:
            return {}

        mode_norm = str(mode).lower().strip()
        metrics = client_metrics or {}
        client_ids = list(client_shared_states.keys())

        # Local updates delta_i = w_i - z_old
        local_updates: Dict[int, TensorState] = {
            int(cid): sub_state_dict(client_shared_states[cid], self.z_state) for cid in client_ids
        }

        # Reference direction for cosine: mean local update across sampled clients.
        ref_update = zeros_like_state_dict(local_updates[client_ids[0]])
        for cid in client_ids:
            ref_update = add_state_dict(ref_update, local_updates[cid])
        ref_update = div_state_dict(ref_update, float(len(client_ids)))

        info: Dict[int, Dict[str, float]] = {}
        for cid_raw in client_ids:
            cid = int(cid_raw)
            c_metrics = metrics.get(cid, {})

            avg_conf = compute_avg_confidence(c_metrics.get("avg_confidence", 0.5), default=0.5)

            val_loss = float(c_metrics.get("val_loss", 0.0))
            if not math.isfinite(val_loss):
                val_loss = 0.0
            val_loss = max(0.0, val_loss)

            cosine = c_metrics.get("cosine_similarity")
            if cosine is None:
                cosine = compute_update_cosine_similarity(local_updates[cid], ref_update)
            cosine = max(-1.0, min(1.0, float(cosine)))

            reliability = estimate_reliability(
                avg_confidence=avg_conf,
                val_loss=val_loss,
                cosine_similarity=cosine,
                beta1=beta1,
                beta2=beta2,
                beta3=beta3,
                mode=mode_norm,
            )

            base_rho = float(rho0) if rho0 is not None else float(self.rho_base_dict.get(cid, self.rho_dict.get(cid, 1.0)))
            prev_rho = float(self.rho_dict.get(cid, base_rho))

            if mode_norm == "fixed":
                new_rho = update_rho(rho0=base_rho, reliability=0.0, eta=0.0, rho_min=rho_min, rho_max=rho_max)
            elif use_ema:
                new_rho = update_rho_with_ema(
                    prev_rho=prev_rho,
                    rho0=base_rho,
                    reliability=reliability,
                    eta=eta,
                    rho_min=rho_min,
                    rho_max=rho_max,
                    ema_decay=ema_decay,
                )
            else:
                new_rho = update_rho(
                    rho0=base_rho,
                    reliability=reliability,
                    eta=eta,
                    rho_min=rho_min,
                    rho_max=rho_max,
                )

            self.rho_dict[cid] = float(new_rho)
            self.rho_base_dict.setdefault(cid, base_rho)

            info[cid] = {
                "rho": float(new_rho),
                "rho_prev": float(prev_rho),
                "rho_base": float(base_rho),
                "reliability": float(reliability),
                "avg_confidence": float(avg_conf),
                "val_loss": float(val_loss),
                "cosine_similarity": float(cosine),
            }

        return info

    def apply_round(
        self,
        client_shared_states: Mapping[int, Mapping[str, torch.Tensor]],
        client_metrics: Optional[Mapping[int, Mapping[str, float]]] = None,
        reliability_cfg: Optional[Mapping[str, object]] = None,
    ) -> ADMMRoundSummary:
        """Apply one ADMM round: optional rho adaptation, z-update, then y_i-update.

        Integration point:
            - If ``reliability_cfg`` is provided, call ``adapt_rho`` before z-update.
            - If None, keep current rho values unchanged (equivalent to fixed-rho behavior).
        """
        if not client_shared_states:
            return ADMMRoundSummary(
                z_state=self.get_z_state(),
                mean_primal_residual=0.0,
                mean_dual_residual=0.0,
                z_shift_l2=0.0,
            )

        # Ensure dual states are aligned with incoming state keys.
        for cid, w_i in client_shared_states.items():
            self.dual_states[int(cid)] = ensure_dual_state(self.dual_states.get(int(cid)), w_i)
            self.rho_dict.setdefault(int(cid), 1.0)
            self.rho_base_dict.setdefault(int(cid), self.rho_dict[int(cid)])

        rho_update_info: Optional[Dict[int, Dict[str, float]]] = None
        if reliability_cfg is not None:
            rho_update_info = self.adapt_rho(
                client_shared_states=client_shared_states,
                client_metrics=client_metrics,
                **dict(reliability_cfg),
            )

        z_old = clone_state_dict(self.z_state)

        z_new = update_global_z(
            client_shared_states=client_shared_states,
            dual_states={cid: self.dual_states[int(cid)] for cid in client_shared_states.keys()},
            rho_dict={cid: self.rho_dict[int(cid)] for cid in client_shared_states.keys()},
        )

        residuals = []
        z_shift = float(torch.sqrt(state_dict_l2_sq(sub_state_dict(z_new, z_old)) + 1e-12).item())
        dual_residuals = []

        for cid, w_i in client_shared_states.items():
            rho_i = self.rho_dict[int(cid)]
            y_old = self.dual_states[int(cid)]
            self.dual_states[int(cid)] = update_dual_y(y_old, w_i, z_new, rho_i)
            residuals.append(primal_residual_l2(w_i, z_new))
            dual_residuals.append(float(rho_i) * float(z_shift))

        self.z_state = clone_state_dict(z_new)
        mean_res = float(sum(residuals) / max(len(residuals), 1))
        mean_dual = float(sum(dual_residuals) / max(len(dual_residuals), 1))
        return ADMMRoundSummary(
            z_state=self.get_z_state(),
            mean_primal_residual=mean_res,
            mean_dual_residual=mean_dual,
            z_shift_l2=float(z_shift),
            rho_update_info=rho_update_info,
        )
