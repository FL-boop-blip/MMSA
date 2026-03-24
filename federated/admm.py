"""Core ADMM utilities for personalized federated learning.

Notation:
- w_i: client i shared parameters
- p_i: client i personalized parameters
- z  : server global shared variable
- y_i: client i dual variable for constraint w_i = z
"""

from typing import Dict, Iterable, Mapping, Optional, Tuple

import torch
import torch.nn as nn

TensorState = Dict[str, torch.Tensor]


def clone_state_dict(state_dict: Mapping[str, torch.Tensor]) -> TensorState:
    """Deep-clone a state dict onto CPU for communication/storage."""
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def zeros_like_state_dict(state_dict: Mapping[str, torch.Tensor]) -> TensorState:
    """Create a zero state dict with same key/tensor shapes."""
    return {k: torch.zeros_like(v.detach().cpu()) for k, v in state_dict.items()}


def add_state_dict(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> TensorState:
    return {k: a[k] + b[k] for k in a.keys()}


def sub_state_dict(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> TensorState:
    return {k: a[k] - b[k] for k in a.keys()}


def scale_state_dict(state: Mapping[str, torch.Tensor], scalar: float) -> TensorState:
    s = float(scalar)
    return {k: v * s for k, v in state.items()}


def div_state_dict(state: Mapping[str, torch.Tensor], scalar: float) -> TensorState:
    s = float(scalar)
    if abs(s) < 1e-12:
        raise ValueError("Cannot divide state dict by near-zero scalar")
    return {k: v / s for k, v in state.items()}


def state_dict_dot(a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Inner product <a, b> over all parameter tensors."""
    total = None
    for k in a.keys():
        val = torch.sum(a[k] * b[k])
        total = val if total is None else total + val
    return total if total is not None else torch.tensor(0.0)


def state_dict_l2_sq(a: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Squared L2 norm ||a||^2 over all tensors."""
    total = None
    for _, v in a.items():
        val = torch.sum(v * v)
        total = val if total is None else total + val
    return total if total is not None else torch.tensor(0.0)


def get_model_shared_state(model: nn.Module) -> TensorState:
    """Extract shared state from model with wrapper/backbone aliases."""
    if hasattr(model, "get_shared_state"):
        return clone_state_dict(model.get_shared_state())
    if hasattr(model, "get_shared_state_dict"):
        return clone_state_dict(model.get_shared_state_dict())
    return clone_state_dict(model.state_dict())


def load_model_shared_state(model: nn.Module, shared_state: Mapping[str, torch.Tensor], strict: bool = False) -> None:
    """Load shared state into model with wrapper/backbone aliases."""
    if hasattr(model, "load_shared_state"):
        model.load_shared_state(dict(shared_state), strict=strict)
        return
    if hasattr(model, "load_shared_state_dict"):
        model.load_shared_state_dict(dict(shared_state))
        return
    model.load_state_dict(dict(shared_state), strict=strict)


def get_model_personalized_state(model: nn.Module) -> TensorState:
    """Extract personalized/local-only state if model supports it."""
    if hasattr(model, "get_personalized_state"):
        return clone_state_dict(model.get_personalized_state())
    if hasattr(model, "get_personalized_state_dict"):
        return clone_state_dict(model.get_personalized_state_dict())
    return {}


def iter_shared_named_parameters(model: nn.Module) -> Iterable[Tuple[str, nn.Parameter]]:
    """Iterate shared parameters for ADMM local objective."""
    if hasattr(model, "iter_shared_parameters"):
        yield from model.iter_shared_parameters()
        return
    if hasattr(model, "iter_shared_named_parameters"):
        yield from model.iter_shared_named_parameters()
        return
    yield from model.named_parameters()


def augmented_lagrangian_term(
    shared_named_params: Iterable[Tuple[str, nn.Parameter]],
    z_state: Mapping[str, torch.Tensor],
    y_state: Mapping[str, torch.Tensor],
    rho_i: float,
) -> torch.Tensor:
    """Compute ADMM augmented term:

        <y_i, w_i - z> + (rho_i / 2) * ||w_i - z||^2

    Args:
        shared_named_params: iterable of (name, current shared param tensor w_i[name]).
        z_state: server shared variable z in state_dict format.
        y_state: client dual variable y_i in state_dict format.
        rho_i: client-specific ADMM penalty coefficient.

    Returns:
        A scalar tensor on the same device as model parameters.
    """
    rho = float(rho_i)
    term = None
    params = list(shared_named_params)

    for name, param in params:
        if name not in z_state:
            continue

        z_t = z_state[name].to(param.device)
        y_t = y_state[name].to(param.device)
        diff = param - z_t

        val = torch.sum(y_t * diff) + 0.5 * rho * torch.sum(diff * diff)
        term = val if term is None else term + val

    if term is None:
        # Keep graph-friendly scalar on model device.
        device = params[0][1].device if params else torch.device("cpu")
        return torch.tensor(0.0, device=device)

    return term


def primal_residual_l2(shared_state: Mapping[str, torch.Tensor], z_state: Mapping[str, torch.Tensor]) -> float:
    """Compute ||w_i - z||_2 for monitoring."""
    diff = sub_state_dict(shared_state, z_state)
    return float(torch.sqrt(state_dict_l2_sq(diff) + 1e-12).item())


def ensure_dual_state(y_state: Optional[Mapping[str, torch.Tensor]], shared_state: Mapping[str, torch.Tensor]) -> TensorState:
    """Create/normalize dual state y_i to match shared state keys/shapes."""
    if y_state is None:
        return zeros_like_state_dict(shared_state)

    out = {}
    for k, v in shared_state.items():
        if k in y_state:
            out[k] = y_state[k].detach().cpu().clone()
        else:
            out[k] = torch.zeros_like(v.detach().cpu())
    return out
