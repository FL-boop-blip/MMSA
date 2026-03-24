"""UP-ADMM-lite: lightweight personalized multimodal federated model."""

from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..subNets import TextSubNet

__all__ = ['UP_ADMM_LITE']


class SimpleSubNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UP_ADMM_LITE(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args

        self.text_in, self.audio_in, self.video_in = args.feature_dims
        text_hidden, audio_hidden, video_hidden = args.hidden_dims

        self.text_out = int(getattr(args, 'text_out', 128))
        self.fusion_dim = int(getattr(args, 'fusion_dim', 128))
        self.shared_hidden_dim = int(getattr(args, 'shared_hidden_dim', 128))
        self.personalized_hidden_dim = int(getattr(args, 'personalized_hidden_dim', 64))

        self.enable_personalized_head = bool(getattr(args, 'enable_personalized_head', True))
        self.enable_confidence_fusion = bool(getattr(args, 'enable_confidence_fusion', True))
        self.enable_uncertainty_head = bool(getattr(args, 'enable_uncertainty_head', True))

        self.confidence_temperature = float(getattr(args, 'confidence_temperature', 1.0))
        self.confidence_floor = float(getattr(args, 'confidence_floor', 0.05))
        self.personalized_scale = float(getattr(args, 'personalized_scale', 1.0))

        drops = getattr(args, 'dropouts', [0.2, 0.2, 0.2, 0.2])
        self.text_dropout = float(drops[0])
        self.audio_dropout = float(drops[1])
        self.video_dropout = float(drops[2])
        self.head_dropout = float(drops[3])

        self.text_encoder = TextSubNet(
            self.text_in,
            text_hidden,
            self.text_out,
            dropout=self.text_dropout,
        )
        self.audio_encoder = SimpleSubNet(self.audio_in, audio_hidden, self.audio_dropout)
        self.video_encoder = SimpleSubNet(self.video_in, video_hidden, self.video_dropout)

        self.text_projection = nn.Linear(self.text_out, self.fusion_dim)
        self.audio_projection = nn.Linear(audio_hidden, self.fusion_dim)
        self.video_projection = nn.Linear(video_hidden, self.fusion_dim)

        if self.enable_uncertainty_head:
            self.confidence_heads = nn.ModuleDict(
                {
                    't': nn.Linear(self.text_out, 1),
                    'a': nn.Linear(audio_hidden, 1),
                    'v': nn.Linear(video_hidden, 1),
                }
            )
        else:
            self.confidence_heads = None

        self.shared_head = nn.Sequential(
            nn.Dropout(self.head_dropout),
            nn.Linear(self.fusion_dim, self.shared_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.shared_hidden_dim, 1),
        )

        self.personalized_residual_head = nn.Sequential(
            nn.Dropout(self.head_dropout),
            nn.Linear(self.fusion_dim, self.personalized_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.personalized_hidden_dim, 1),
        )

        self._shared_prefixes = (
            'text_encoder.',
            'audio_encoder.',
            'video_encoder.',
            'text_projection.',
            'audio_projection.',
            'video_projection.',
            'confidence_heads.',
            'shared_head.',
        )
        self._personalized_prefixes = ('personalized_residual_head.',)

    def _is_shared_key(self, name: str) -> bool:
        return any(name.startswith(p) for p in self._shared_prefixes)

    def _is_personalized_key(self, name: str) -> bool:
        return any(name.startswith(p) for p in self._personalized_prefixes)

    def iter_shared_named_parameters(self) -> Iterable[Tuple[str, nn.Parameter]]:
        for name, param in self.named_parameters():
            if self._is_shared_key(name):
                yield name, param

    def get_shared_state_dict(self) -> Dict[str, torch.Tensor]:
        state = self.state_dict()
        return {k: v.detach().cpu().clone() for k, v in state.items() if self._is_shared_key(k)}

    def load_shared_state_dict(self, shared_state: Dict[str, torch.Tensor]) -> None:
        own_state = self.state_dict()
        with torch.no_grad():
            for key, value in shared_state.items():
                if key in own_state:
                    own_state[key].copy_(value.to(own_state[key].device))

    def get_personalized_state_dict(self) -> Dict[str, torch.Tensor]:
        state = self.state_dict()
        return {k: v.detach().cpu().clone() for k, v in state.items() if self._is_personalized_key(k)}

    def load_personalized_state_dict(self, personal_state: Dict[str, torch.Tensor]) -> None:
        own_state = self.state_dict()
        with torch.no_grad():
            for key, value in personal_state.items():
                if key in own_state:
                    own_state[key].copy_(value.to(own_state[key].device))

    def _pad_or_truncate_last_dim(self, x: torch.Tensor, target_dim: int) -> torch.Tensor:
        cur_dim = x.size(-1)
        if cur_dim == target_dim:
            return x
        if cur_dim > target_dim:
            return x[..., :target_dim]
        pad_size = target_dim - cur_dim
        return F.pad(x, (0, pad_size), value=0.0)

    def _prepare_text(self, text_x: torch.Tensor) -> torch.Tensor:
        if text_x.dim() == 2:
            text_x = text_x.unsqueeze(1)
        elif text_x.dim() == 3 and text_x.size(1) == 3 and text_x.size(2) != self.text_in:
            # TODO(research): if use_bert=True, replace this with a dedicated language encoder.
            text_x = text_x.transpose(1, 2)
        elif text_x.dim() > 3:
            text_x = text_x.view(text_x.size(0), text_x.size(1), -1)

        text_x = self._pad_or_truncate_last_dim(text_x, self.text_in)
        return text_x.float()

    def _prepare_av(self, x: torch.Tensor, in_dim: int) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)
        elif x.dim() > 3:
            x = x.view(x.size(0), -1)
        x = self._pad_or_truncate_last_dim(x, in_dim)
        return x.float()

    def _compute_confidence(self, feat_t, feat_a, feat_v):
        if not self.enable_uncertainty_head or self.confidence_heads is None:
            neutral = torch.full(
                (feat_t.size(0), 1),
                0.5,
                device=feat_t.device,
                dtype=feat_t.dtype,
            )
            return neutral, neutral.clone(), neutral.clone()

        logits_t = self.confidence_heads['t'](feat_t) / self.confidence_temperature
        logits_a = self.confidence_heads['a'](feat_a) / self.confidence_temperature
        logits_v = self.confidence_heads['v'](feat_v) / self.confidence_temperature

        conf_t = self.confidence_floor + (1.0 - self.confidence_floor) * torch.sigmoid(logits_t)
        conf_a = self.confidence_floor + (1.0 - self.confidence_floor) * torch.sigmoid(logits_a)
        conf_v = self.confidence_floor + (1.0 - self.confidence_floor) * torch.sigmoid(logits_v)

        return conf_t, conf_a, conf_v

    def forward(self, text_x, audio_x, video_x):
        text_seq = self._prepare_text(text_x)
        audio_vec = self._prepare_av(audio_x, self.audio_in)
        video_vec = self._prepare_av(video_x, self.video_in)

        feat_t = self.text_encoder(text_seq)
        feat_a = self.audio_encoder(audio_vec)
        feat_v = self.video_encoder(video_vec)

        proj_t = self.text_projection(feat_t)
        proj_a = self.audio_projection(feat_a)
        proj_v = self.video_projection(feat_v)

        conf_t, conf_a, conf_v = self._compute_confidence(feat_t, feat_a, feat_v)
        confidences = torch.cat([conf_t, conf_a, conf_v], dim=1)

        if self.enable_confidence_fusion:
            weights = confidences / (confidences.sum(dim=1, keepdim=True) + 1e-6)
        else:
            weights = torch.ones_like(confidences) / 3.0

        fused = (
            weights[:, 0:1] * proj_t
            + weights[:, 1:2] * proj_a
            + weights[:, 2:3] * proj_v
        )

        pred_shared = self.shared_head(fused)

        if self.enable_personalized_head:
            pred_residual = self.personalized_residual_head(fused)
        else:
            pred_residual = torch.zeros_like(pred_shared)

        pred = pred_shared + self.personalized_scale * pred_residual

        return {
            'Feature_t': feat_t,
            'Feature_a': feat_a,
            'Feature_v': feat_v,
            'Feature_f': fused,
            'Confidences': confidences,
            'FusionWeights': weights,
            'M_shared': pred_shared,
            'M_residual': pred_residual,
            'M': pred,
        }
