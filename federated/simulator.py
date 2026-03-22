"""Federated simulation orchestration (single machine, cross-silo style)."""

import copy
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch


@dataclass
class FederatedConfig:
    """Minimal config interface for federated simulation."""

    num_clients: int
    sample_ratio: float = 1.0
    local_epochs: int = 1
    partition_mode: str = "iid"

    num_rounds: int = 5
    seed: int = 1111


class FedAvgSimulationPlan:
    """Backward-compatible client sampler used by old FedAvg trainer code."""

    def __init__(
        self,
        client_indices: Dict[int, List[int]],
        client_sample_ratio: float = 1.0,
        seed: int = 1111,
    ):
        self.client_indices = client_indices
        self.client_sample_ratio = float(client_sample_ratio)
        self.seed = int(seed)
        self.client_ids = sorted([cid for cid, idxs in client_indices.items() if len(idxs) > 0])

        if not self.client_ids:
            raise ValueError("No non-empty clients are available for simulation")

    def sample_clients(self, round_idx: int) -> List[int]:
        rng = np.random.RandomState(self.seed + int(round_idx) * 9973)
        sample_k = max(1, int(round(len(self.client_ids) * self.client_sample_ratio)))
        sample_k = min(sample_k, len(self.client_ids))
        picked = rng.choice(self.client_ids, size=sample_k, replace=False)
        return sorted([int(x) for x in picked.tolist()])


class FederatedSimulator:
    """Generic federated simulator with callback hooks.

    The simulator is intentionally callback-driven so it can be extended later for:
    - personalized heads (client-specific state management)
    - ADMM/other advanced server update rules
    """

    def __init__(
        self,
        config: FederatedConfig,
        client_indices: Dict[int, List[int]],
        client_loaders: Dict[int, Any],
    ):
        self.config = config
        self.client_indices = client_indices
        self.client_loaders = client_loaders

        self.client_ids = sorted([cid for cid, idxs in client_indices.items() if len(idxs) > 0])
        if not self.client_ids:
            raise ValueError("No non-empty clients are available for simulation")

    def sample_clients(self, round_idx: int) -> List[int]:
        rng = np.random.RandomState(int(self.config.seed) + int(round_idx) * 9973)
        sample_k = max(1, int(round(len(self.client_ids) * float(self.config.sample_ratio))))
        sample_k = min(sample_k, len(self.client_ids))
        picked = rng.choice(self.client_ids, size=sample_k, replace=False)
        return sorted([int(x) for x in picked.tolist()])

    @staticmethod
    def _default_load_shared_state(model: torch.nn.Module, shared_state: Dict[str, torch.Tensor]) -> None:
        model.load_state_dict(shared_state, strict=False)

    def run_round(
        self,
        round_idx: int,
        global_model: torch.nn.Module,
        local_train_fn: Callable[[int, torch.nn.Module, Any, int], Dict[str, Any]],
        extract_shared_state_fn: Callable[[torch.nn.Module], Dict[str, torch.Tensor]],
        server_aggregate_fn: Callable[[List[Dict[str, torch.Tensor]], List[int], int], Dict[str, torch.Tensor]],
        load_shared_state_fn: Optional[Callable[[torch.nn.Module, Dict[str, torch.Tensor]], None]] = None,
    ) -> Dict[str, Any]:
        """Run one communication round.

        Expected callback conventions:
        - ``local_train_fn`` returns a dict; optional keys:
          - ``shared_state``: client shared state to upload
          - ``num_samples``: client sample size for weighted aggregation
          - any custom diagnostics/metrics
        """
        loader = load_shared_state_fn or self._default_load_shared_state
        selected_clients = self.sample_clients(round_idx)

        local_shared_states: List[Dict[str, torch.Tensor]] = []
        local_sample_counts: List[int] = []
        local_logs: Dict[int, Dict[str, Any]] = {}

        for client_id in selected_clients:
            local_model = copy.deepcopy(global_model)
            result = local_train_fn(
                int(client_id),
                local_model,
                self.client_loaders[int(client_id)],
                int(self.config.local_epochs),
            )
            result = result or {}

            shared_state = result.get("shared_state", extract_shared_state_fn(local_model))
            num_samples = int(result.get("num_samples", len(self.client_indices[int(client_id)])))

            local_shared_states.append(shared_state)
            local_sample_counts.append(num_samples)
            local_logs[int(client_id)] = result

        aggregated_shared_state = server_aggregate_fn(local_shared_states, local_sample_counts, int(round_idx))
        loader(global_model, aggregated_shared_state)

        return {
            "round": int(round_idx),
            "selected_clients": selected_clients,
            "local_sample_counts": local_sample_counts,
            "local_logs": local_logs,
            "aggregated_shared_state": aggregated_shared_state,
        }

    def run(
        self,
        global_model: torch.nn.Module,
        local_train_fn: Callable[[int, torch.nn.Module, Any, int], Dict[str, Any]],
        extract_shared_state_fn: Callable[[torch.nn.Module], Dict[str, torch.Tensor]],
        server_aggregate_fn: Callable[[List[Dict[str, torch.Tensor]], List[int], int], Dict[str, torch.Tensor]],
        evaluate_fn: Optional[Callable[[torch.nn.Module, int], Dict[str, Any]]] = None,
        load_shared_state_fn: Optional[Callable[[torch.nn.Module, Dict[str, torch.Tensor]], None]] = None,
    ) -> Dict[str, Any]:
        """Run full federated simulation loop for ``config.num_rounds`` rounds."""
        history = []
        for round_idx in range(1, int(self.config.num_rounds) + 1):
            round_result = self.run_round(
                round_idx=round_idx,
                global_model=global_model,
                local_train_fn=local_train_fn,
                extract_shared_state_fn=extract_shared_state_fn,
                server_aggregate_fn=server_aggregate_fn,
                load_shared_state_fn=load_shared_state_fn,
            )

            if evaluate_fn is not None:
                round_result["evaluation"] = evaluate_fn(global_model, int(round_idx))

            history.append(round_result)

        return {
            "history": history,
            "final_shared_state": extract_shared_state_fn(global_model),
        }
