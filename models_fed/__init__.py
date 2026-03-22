"""Model helpers for federated experiments."""

from .confidence_fusion import ConfidenceAwareFusion, ScalarConfidenceHead, confidence_uncertainty_loss
from .fed_personalized_wrapper import (
    FedMultimodalModelWrapper,
    GlobalSharedHead,
    PersonalizedHead,
)
from .mmsa_backbone import build_mmsa_backbone

__all__ = [
    "build_mmsa_backbone",
    "GlobalSharedHead",
    "PersonalizedHead",
    "FedMultimodalModelWrapper",
    "ScalarConfidenceHead",
    "ConfidenceAwareFusion",
    "confidence_uncertainty_loss",
]
