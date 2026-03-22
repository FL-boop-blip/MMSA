"""Rule-based reliability estimation and adaptive ADMM rho update.

This module is intentionally lightweight and deterministic so it is easy to
ablate and debug in personalized federated learning experiments.
"""

from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence, Union

import torch

Number = Union[int, float]
ConfidenceInput = Union[Number, torch.Tensor, Sequence[Number], Mapping[str, Number]]


def _safe_float(value: object, default: float = 0.0) -> float:
    """Convert value to finite float; fallback to default on failure."""
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(out):
        return float(default)
    return out


def _clip(value: float, vmin: float, vmax: float) -> float:
    return max(float(vmin), min(float(vmax), float(value)))


def _sigmoid_stable(x: float) -> float:
    """Numerically stable sigmoid for scalar inputs."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_avg_confidence(
    confidences: Optional[ConfidenceInput],
    default: float = 0.5,
    clamp_min: float = 0.0,
    clamp_max: float = 1.0,
) -> float:
    """Compute a robust mean confidence in [0, 1].

    Args:
        confidences: one of
            - scalar confidence
            - tensor confidence (any shape)
            - sequence of scalar confidences
            - mapping like {"text": c_t, "audio": c_a, "vision": c_v}
        default: fallback value when input is missing/invalid.
        clamp_min: lower bound after averaging.
        clamp_max: upper bound after averaging.

    Returns:
        A clipped scalar confidence.
    """
    if confidences is None:
        return _clip(_safe_float(default, 0.5), clamp_min, clamp_max)

    if torch.is_tensor(confidences):
        if confidences.numel() == 0:
            return _clip(_safe_float(default, 0.5), clamp_min, clamp_max)
        value = float(confidences.detach().float().mean().item())
        return _clip(value, clamp_min, clamp_max)

    if isinstance(confidences, Mapping):
        values = [_safe_float(v, default) for v in confidences.values()]
        if not values:
            return _clip(_safe_float(default, 0.5), clamp_min, clamp_max)
        return _clip(sum(values) / len(values), clamp_min, clamp_max)

    if isinstance(confidences, Sequence) and not isinstance(confidences, (str, bytes)):
        values = [_safe_float(v, default) for v in confidences]
        if not values:
            return _clip(_safe_float(default, 0.5), clamp_min, clamp_max)
        return _clip(sum(values) / len(values), clamp_min, clamp_max)

    return _clip(_safe_float(confidences, default), clamp_min, clamp_max)


def compute_update_cosine_similarity(
    update_a: Mapping[str, torch.Tensor],
    update_b: Mapping[str, torch.Tensor],
    eps: float = 1e-12,
) -> float:
    """Compute cosine similarity between two parameter updates.

    Both inputs are expected to be state_dict-like parameter *deltas*
    (not raw parameters), e.g., ``delta_i = w_i - z``.

    Returns:
        cosine in [-1, 1], or 0 when updates are degenerate.
    """
    common_keys = [k for k in update_a.keys() if k in update_b]
    if not common_keys:
        return 0.0

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0

    for key in common_keys:
        a = update_a[key].detach().float().view(-1)
        b = update_b[key].detach().float().view(-1)

        # Skip incompatible tensors defensively to avoid runtime errors in ablations.
        if a.numel() != b.numel():
            continue

        dot += float(torch.dot(a, b).item())
        norm_a_sq += float(torch.dot(a, a).item())
        norm_b_sq += float(torch.dot(b, b).item())

    denom = math.sqrt(max(norm_a_sq, 0.0)) * math.sqrt(max(norm_b_sq, 0.0)) + float(eps)
    if denom <= float(eps):
        return 0.0

    cos = dot / denom
    return _clip(cos, -1.0, 1.0)


def estimate_reliability(
    avg_confidence: float,
    val_loss: float,
    cosine_similarity: float,
    beta1: float = 1.0,
    beta2: float = 1.0,
    beta3: float = 1.0,
    mode: str = "full",
) -> float:
    """Estimate client reliability with rule-based features.

    Supported modes for ablation:
        - ``fixed``: return 0.0 (no adaptive signal)
        - ``confidence_only``: sigmoid(beta1 * confidence)
        - ``full``: sigmoid(beta1 * confidence - beta2 * val_loss + beta3 * cosine)
    """
    m = str(mode).lower().strip()

    c = compute_avg_confidence(avg_confidence, default=0.5)
    v = max(0.0, _safe_float(val_loss, 0.0))
    s = _clip(_safe_float(cosine_similarity, 0.0), -1.0, 1.0)

    if m == "fixed":
        return 0.0
    if m == "confidence_only":
        logit = _safe_float(beta1, 1.0) * c
        return _clip(_sigmoid_stable(logit), 0.0, 1.0)
    if m == "full":
        logit = _safe_float(beta1, 1.0) * c - _safe_float(beta2, 1.0) * v + _safe_float(beta3, 1.0) * s
        return _clip(_sigmoid_stable(logit), 0.0, 1.0)

    raise ValueError(f"Unsupported reliability mode: {mode}")


def update_rho(
    rho0: float,
    reliability: float,
    eta: float,
    rho_min: float,
    rho_max: float,
) -> float:
    """Rule-based adaptive rho update.

    Formula:
        rho_i = clip(rho0 * (1 + eta * r_i), rho_min, rho_max)
    """
    r0 = max(_safe_float(rho0, 1.0), 1e-12)
    r = _clip(_safe_float(reliability, 0.0), 0.0, 1.0)
    e = _safe_float(eta, 0.0)

    lo = _safe_float(rho_min, 1e-6)
    hi = _safe_float(rho_max, 1e6)
    if lo > hi:
        lo, hi = hi, lo

    rho_target = r0 * (1.0 + e * r)
    return _clip(rho_target, lo, hi)


def update_rho_with_ema(
    prev_rho: float,
    rho0: float,
    reliability: float,
    eta: float,
    rho_min: float,
    rho_max: float,
    ema_decay: float = 0.9,
) -> float:
    """Adaptive rho with EMA smoothing for stability.

    Steps:
        1) rho_target = update_rho(...)
        2) rho_smooth = ema_decay * prev_rho + (1 - ema_decay) * rho_target
        3) clip rho_smooth into [rho_min, rho_max]
    """
    target = update_rho(
        rho0=rho0,
        reliability=reliability,
        eta=eta,
        rho_min=rho_min,
        rho_max=rho_max,
    )

    decay = _clip(_safe_float(ema_decay, 0.9), 0.0, 1.0)
    prev = _safe_float(prev_rho, target)
    smooth = decay * prev + (1.0 - decay) * target

    lo = min(_safe_float(rho_min, 1e-6), _safe_float(rho_max, 1e6))
    hi = max(_safe_float(rho_min, 1e-6), _safe_float(rho_max, 1e6))
    return _clip(smooth, lo, hi)
