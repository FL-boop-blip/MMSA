"""Lightweight confidence heads + confidence-aware fusion for 3-modality models.

Compatible with federated learning setup:
- all modules are standard deterministic nn layers
- easy to place in shared or personalized parameter groups later
"""

from typing import Dict, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

TaskType = Literal["regression", "classification"]


class ScalarConfidenceHead(nn.Module):
    """Map one modality representation h_m -> scalar confidence c_m in (0, 1)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        confidence_floor: float = 0.02,
        confidence_temperature: float = 1.0,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(int(in_dim)),
            nn.Linear(int(in_dim), int(hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), 1),
        )

        self.confidence_floor = float(confidence_floor)
        self.confidence_temperature = float(confidence_temperature)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # logit -> sigmoid, then constrain away from exact 0/1 for numerical stability.
        logit = self.mlp(h) / max(self.confidence_temperature, 1e-6)
        c = torch.sigmoid(logit)
        c = self.confidence_floor + (1.0 - 2.0 * self.confidence_floor) * c
        return c


class ConfidenceAwareFusion(nn.Module):
    """Compute confidence-aware fusion from text/audio/vision representations.

    Inputs:
        h_t, h_a, h_v: [B, D_t], [B, D_a], [B, D_v]
    Outputs:
        fused representation and modality confidences/weights
    """

    def __init__(
        self,
        text_dim: int,
        audio_dim: int,
        vision_dim: int,
        fusion_dim: int,
        conf_hidden_dim: int = 64,
        score_hidden_dim: int = 64,
        dropout: float = 0.1,
        alpha_temperature: float = 1.0,
        confidence_gamma: float = 1.0,
        confidence_floor: float = 0.02,
    ):
        super().__init__()

        self.proj_t = nn.Linear(int(text_dim), int(fusion_dim))
        self.proj_a = nn.Linear(int(audio_dim), int(fusion_dim))
        self.proj_v = nn.Linear(int(vision_dim), int(fusion_dim))

        self.conf_t = ScalarConfidenceHead(
            in_dim=int(text_dim),
            hidden_dim=int(conf_hidden_dim),
            dropout=float(dropout),
            confidence_floor=float(confidence_floor),
        )
        self.conf_a = ScalarConfidenceHead(
            in_dim=int(audio_dim),
            hidden_dim=int(conf_hidden_dim),
            dropout=float(dropout),
            confidence_floor=float(confidence_floor),
        )
        self.conf_v = ScalarConfidenceHead(
            in_dim=int(vision_dim),
            hidden_dim=int(conf_hidden_dim),
            dropout=float(dropout),
            confidence_floor=float(confidence_floor),
        )

        # Lightweight modality scoring heads over projected features.
        self.score_t = nn.Sequential(
            nn.Linear(int(fusion_dim), int(score_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(score_hidden_dim), 1),
        )
        self.score_a = nn.Sequential(
            nn.Linear(int(fusion_dim), int(score_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(score_hidden_dim), 1),
        )
        self.score_v = nn.Sequential(
            nn.Linear(int(fusion_dim), int(score_hidden_dim)),
            nn.ReLU(inplace=True),
            nn.Linear(int(score_hidden_dim), 1),
        )

        self.alpha_temperature = float(alpha_temperature)
        self.confidence_gamma = float(confidence_gamma)

    @staticmethod
    def _to_logit(prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        p = prob.clamp(min=eps, max=1.0 - eps)
        return torch.log(p) - torch.log1p(-p)

    def forward(self, h_t: torch.Tensor, h_a: torch.Tensor, h_v: torch.Tensor) -> Dict[str, torch.Tensor]:
        z_t = self.proj_t(h_t)
        z_a = self.proj_a(h_a)
        z_v = self.proj_v(h_v)

        c_t = self.conf_t(h_t)
        c_a = self.conf_a(h_a)
        c_v = self.conf_v(h_v)

        # alpha_m score depends on both modality feature and confidence.
        s_t = self.score_t(z_t) + self.confidence_gamma * self._to_logit(c_t)
        s_a = self.score_a(z_a) + self.confidence_gamma * self._to_logit(c_a)
        s_v = self.score_v(z_v) + self.confidence_gamma * self._to_logit(c_v)

        scores = torch.cat([s_t, s_a, s_v], dim=1)  # [B, 3]
        alphas = F.softmax(scores / max(self.alpha_temperature, 1e-6), dim=1)

        fused = (
            alphas[:, 0:1] * z_t
            + alphas[:, 1:2] * z_a
            + alphas[:, 2:3] * z_v
        )

        confidences = torch.cat([c_t, c_a, c_v], dim=1)

        return {
            "fused": fused,
            "alphas": alphas,
            "confidences": confidences,
            "c_t": c_t,
            "c_a": c_a,
            "c_v": c_v,
            "z_t": z_t,
            "z_a": z_a,
            "z_v": z_v,
        }


def confidence_uncertainty_loss(
    confidences: torch.Tensor,
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    task: TaskType = "regression",
    beta: float = 1.0,
    reg_weight: float = 0.01,
) -> torch.Tensor:
    """Simple, stable uncertainty loss.

    Principle:
        larger prediction error -> lower target confidence

    Implementation:
        target_conf = exp(-beta * detached_error)
        L_align = SmoothL1(confidences, target_conf)
        L_reg   = mean((confidences - 0.5)^2)   # prevent early saturation
        L_unc   = L_align + reg_weight * L_reg
    """
    if task == "classification":
        # y_pred: [B, C], y_true: [B] or [B, 1]
        if y_true.dim() > 1:
            y_true = y_true.view(-1)
        error = F.cross_entropy(y_pred, y_true.long(), reduction="none")
    else:
        # regression: y_pred/y_true [B, d] or [B, 1]
        error = torch.mean(torch.abs(y_pred - y_true), dim=1)

    target_conf = torch.exp(-float(beta) * error.detach())  # [B]
    target_conf = target_conf.unsqueeze(1).expand_as(confidences)  # [B, 3]

    align_loss = F.smooth_l1_loss(confidences, target_conf)
    reg_loss = torch.mean((confidences - 0.5) ** 2)
    return align_loss + float(reg_weight) * reg_loss
