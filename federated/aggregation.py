"""Server-side aggregation methods for federated learning."""

from typing import Dict, List

import torch


def fedavg_aggregate_state_dict(
    local_states: List[Dict[str, torch.Tensor]],
    local_sample_counts: List[int],
) -> Dict[str, torch.Tensor]:
    """Aggregate local model weights with classic FedAvg.

    Args:
        local_states: List of model ``state_dict`` from participating clients.
        local_sample_counts: Number of training samples used per client.

    Returns:
        Aggregated global state dict.
    """
    if not local_states:
        raise ValueError("local_states must not be empty")

    total_samples = float(sum(max(int(n), 0) for n in local_sample_counts))
    if total_samples <= 0:
        # Fallback: equal averaging when sample sizes are unavailable.
        total_samples = float(len(local_states))
        local_sample_counts = [1 for _ in local_states]

    aggregated = {}
    for key in local_states[0].keys():
        weighted = None
        for state, n in zip(local_states, local_sample_counts):
            weight = float(max(int(n), 0)) / total_samples
            tensor = state[key].detach().cpu()
            weighted = tensor * weight if weighted is None else weighted + tensor * weight
        aggregated[key] = weighted

    return aggregated
