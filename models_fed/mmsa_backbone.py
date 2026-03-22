"""Construct MMSA models for federated simulation while reusing original backbone code."""

from MMSA.models import AMIO


def build_mmsa_backbone(args):
    """Build one MMSA model instance using the original AMIO factory."""
    model = AMIO(args)
    model.to(args.device)
    return model
