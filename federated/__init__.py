"""Lightweight federated simulation utilities (single-machine)."""

from .admm import (
    TensorState,
    augmented_lagrangian_term,
    ensure_dual_state,
    get_model_personalized_state,
    get_model_shared_state,
    iter_shared_named_parameters,
    load_model_shared_state,
)
from .aggregation import fedavg_aggregate_state_dict
from .client import ADMMClient, ADMMClientResult
from .partition import (
    ClientPartitionResult,
    ModalitySkewSubset,
    build_client_dataloaders,
    build_client_partitions,
    build_iid_client_indices,
)
from .reliability import (
    compute_avg_confidence,
    compute_update_cosine_similarity,
    estimate_reliability,
    update_rho,
    update_rho_with_ema,
)
from .server import ADMMRoundSummary, ADMMServer, update_dual_y, update_global_z
from .simulator import FederatedConfig, FederatedSimulator, FedAvgSimulationPlan

__all__ = [
    "TensorState",
    "augmented_lagrangian_term",
    "ensure_dual_state",
    "get_model_shared_state",
    "load_model_shared_state",
    "get_model_personalized_state",
    "iter_shared_named_parameters",
    "compute_avg_confidence",
    "compute_update_cosine_similarity",
    "estimate_reliability",
    "update_rho",
    "update_rho_with_ema",
    "update_global_z",
    "update_dual_y",
    "ADMMRoundSummary",
    "ADMMServer",
    "ADMMClientResult",
    "ADMMClient",
    "ClientPartitionResult",
    "ModalitySkewSubset",
    "build_iid_client_indices",
    "build_client_partitions",
    "build_client_dataloaders",
    "fedavg_aggregate_state_dict",
    "FederatedConfig",
    "FederatedSimulator",
    "FedAvgSimulationPlan",
]
