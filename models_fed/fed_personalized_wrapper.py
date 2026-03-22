"""Personalized FL wrapper for multimodal models.

Minimal split:
- shared head (aggregated globally)
- personalized residual head (kept locally)

The backbone is reused as-is and is not modified.
"""

from typing import Any, Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn


def _clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def _state_with_prefix(module: nn.Module, prefix: str) -> Dict[str, torch.Tensor]:
    return {f"{prefix}{k}": v.detach().cpu().clone() for k, v in module.state_dict().items()}


class GlobalSharedHead(nn.Module):
    """Shared prediction head participating in federated aggregation."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Dropout(float(dropout)),
                nn.Linear(int(in_dim), hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, int(out_dim)),
            )
        else:
            self.net = nn.Linear(int(in_dim), int(out_dim))

    def forward(self, fusion_feature: torch.Tensor) -> torch.Tensor:
        return self.net(fusion_feature)


class PersonalizedHead(nn.Module):
    """Client-specific residual head, never aggregated globally."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 0, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim > 0:
            self.net = nn.Sequential(
                nn.Dropout(float(dropout)),
                nn.Linear(int(in_dim), hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, int(out_dim)),
            )
        else:
            self.net = nn.Linear(int(in_dim), int(out_dim))

    def forward(self, fusion_feature: torch.Tensor) -> torch.Tensor:
        return self.net(fusion_feature)


class FedMultimodalModelWrapper(nn.Module):
    """Wrap an existing multimodal backbone with shared + personalized heads.

    Forward output:
        y_hat = shared_head(f) + personalized_head(f)
    where ``f`` is the fusion feature from backbone output.
    """

    def __init__(
        self,
        backbone: nn.Module,
        fusion_dim: int,
        out_dim: int,
        shared_hidden_dim: int = 0,
        personalized_hidden_dim: int = 0,
        dropout: float = 0.0,
        fusion_key: str = "Feature_f",
        include_backbone_in_shared: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.fusion_key = str(fusion_key)
        self.include_backbone_in_shared = bool(include_backbone_in_shared)

        self.shared_head = GlobalSharedHead(
            in_dim=int(fusion_dim),
            out_dim=int(out_dim),
            hidden_dim=int(shared_hidden_dim),
            dropout=float(dropout),
        )
        self.personalized_head = PersonalizedHead(
            in_dim=int(fusion_dim),
            out_dim=int(out_dim),
            hidden_dim=int(personalized_hidden_dim),
            dropout=float(dropout),
        )

    def _extract_fusion_feature(self, backbone_output: Any) -> torch.Tensor:
        if isinstance(backbone_output, dict):
            if self.fusion_key not in backbone_output:
                raise KeyError(
                    f"Fusion key '{self.fusion_key}' not found in backbone output keys: "
                    f"{list(backbone_output.keys())}"
                )
            return backbone_output[self.fusion_key]

        if torch.is_tensor(backbone_output):
            # Fallback path: treat tensor output as fusion feature.
            return backbone_output

        raise TypeError(
            "Backbone output must be dict (containing fusion key) or tensor; "
            f"got {type(backbone_output)}"
        )

    def forward(self, *args, **kwargs) -> Dict[str, torch.Tensor]:
        backbone_output = self.backbone(*args, **kwargs)
        fusion_feature = self._extract_fusion_feature(backbone_output)

        shared_pred = self.shared_head(fusion_feature)
        personalized_pred = self.personalized_head(fusion_feature)
        final_pred = shared_pred + personalized_pred

        if isinstance(backbone_output, dict):
            outputs: Dict[str, torch.Tensor] = dict(backbone_output)
        else:
            outputs = {}

        outputs[self.fusion_key] = fusion_feature
        outputs["M_shared"] = shared_pred
        outputs["M_personalized"] = personalized_pred
        outputs["M"] = final_pred
        return outputs

    def iter_shared_parameters(self, include_backbone: Optional[bool] = None) -> Iterable[Tuple[str, nn.Parameter]]:
        include_backbone = self.include_backbone_in_shared if include_backbone is None else bool(include_backbone)

        if include_backbone:
            for name, param in self.backbone.named_parameters():
                yield f"backbone.{name}", param

        for name, param in self.shared_head.named_parameters():
            yield f"shared_head.{name}", param

    def get_shared_state(self, include_backbone: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """Return shared parameters for server aggregation.

        By default only ``shared_head`` is included.
        Set ``include_backbone=True`` if you also want to aggregate backbone params.
        """
        include_backbone = self.include_backbone_in_shared if include_backbone is None else bool(include_backbone)

        state = _state_with_prefix(self.shared_head, "shared_head.")
        if include_backbone:
            state.update(_state_with_prefix(self.backbone, "backbone."))
        return state

    def load_shared_state(self, shared_state: Dict[str, torch.Tensor], strict: bool = False) -> None:
        """Load shared parameters from server state.

        Supported key styles:
        - prefixed keys: ``shared_head.*`` and optional ``backbone.*``
        - unprefixed keys: treated as ``shared_head`` state dict
        """
        if not shared_state:
            return

        has_prefixed = any(k.startswith("shared_head.") or k.startswith("backbone.") for k in shared_state.keys())

        if has_prefixed:
            shared_block = {
                k[len("shared_head.") :]: v
                for k, v in shared_state.items()
                if k.startswith("shared_head.")
            }
            if shared_block:
                self.shared_head.load_state_dict(shared_block, strict=strict)

            backbone_block = {
                k[len("backbone.") :]: v
                for k, v in shared_state.items()
                if k.startswith("backbone.")
            }
            if backbone_block:
                self.backbone.load_state_dict(backbone_block, strict=strict)
        else:
            self.shared_head.load_state_dict(shared_state, strict=strict)

    def get_personalized_state(self) -> Dict[str, torch.Tensor]:
        """Return local-only personalized head state."""
        return _state_with_prefix(self.personalized_head, "personalized_head.")

    def load_personalized_state(self, personalized_state: Dict[str, torch.Tensor], strict: bool = False) -> None:
        """Load local personalized head state (client-side only)."""
        if not personalized_state:
            return

        has_prefix = any(k.startswith("personalized_head.") for k in personalized_state.keys())
        if has_prefix:
            block = {
                k[len("personalized_head.") :]: v
                for k, v in personalized_state.items()
                if k.startswith("personalized_head.")
            }
            self.personalized_head.load_state_dict(block, strict=strict)
        else:
            self.personalized_head.load_state_dict(personalized_state, strict=strict)

    def clone_shared_state(self, include_backbone: Optional[bool] = None) -> Dict[str, torch.Tensor]:
        """Explicit clone helper for convenience in trainers."""
        return _clone_state_dict(self.get_shared_state(include_backbone=include_backbone))

    def clone_personalized_state(self) -> Dict[str, torch.Tensor]:
        """Explicit clone helper for convenience in trainers."""
        return _clone_state_dict(self.get_personalized_state())
