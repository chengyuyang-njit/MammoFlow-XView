"""Loss adapter for plugging a frozen scorer into MammoFlow."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def prepare_generated_mammogram(image: torch.Tensor, size: int = 384) -> torch.Tensor:
    """Differentiable counterpart of scorer preprocessing for one image batch."""
    x = image.mean(dim=1, keepdim=True)
    prepared = []
    for sample in x:
        mask = sample.detach()[0] > 0.02
        columns = mask.sum(0)
        edge = max(1, len(columns) // 5)
        if columns[-edge:].sum() > columns[:edge].sum():
            sample = sample.flip(-1)
            mask = mask.flip(-1)
        ys, xs = torch.where(mask)
        if len(xs):
            sample = sample[:, int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
        sample = F.interpolate(sample[None], (size, size), mode="bilinear", align_corners=False)[0]
        foreground = sample.detach() > 0.02
        values = sample[foreground]
        if len(values):
            std = values.std(unbiased=values.numel() > 1).clamp_min(1e-4)
            sample = ((sample - values.mean()) / std).clamp(-5, 5) / 5
        prepared.append(sample)
    return torch.stack(prepared)


class FrozenConsistencyLoss(nn.Module):
    def __init__(self, scorer: nn.Module) -> None:
        super().__init__()
        self.scorer = scorer.eval()
        for parameter in self.scorer.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenConsistencyLoss":
        # Keep dropout/norm behavior fixed even when the parent trainer enters train mode.
        super().train(mode)
        self.scorer.eval()
        return self

    def forward(self, cc: torch.Tensor, mlo: torch.Tensor) -> torch.Tensor:
        # Do not use torch.no_grad(): gradients must reach generated pixels.
        logits = self.scorer(cc, mlo)
        return F.softplus(-logits).mean()

