"""Cross-view scorer whose output is a same-breast compatibility logit."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvEncoder(nn.Module):
    """Small reference encoder; replace with a pretrained mammography backbone."""

    def __init__(self, in_channels: int = 1, width: int = 32) -> None:
        super().__init__()
        blocks = []
        channels = in_channels
        for out_channels in (width, 2 * width, 4 * width):
            blocks.extend(
                [
                    nn.Conv2d(channels, out_channels, 3, stride=2, padding=1),
                    nn.GroupNorm(8, out_channels),
                    nn.SiLU(),
                ]
            )
            channels = out_channels
        self.net = nn.Sequential(*blocks)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class CrossViewScorer(nn.Module):
    """Score a CC/MLO pair using shared features and local token matching.

    The two views do not have pixelwise correspondence. We therefore compare
    each CC feature token with its best MLO token (and vice versa), then combine
    this symmetric local-match statistic with global pair features.
    """

    def __init__(self, in_channels: int = 1, width: int = 32, token_grid: int = 16) -> None:
        super().__init__()
        self.encoder = ConvEncoder(in_channels, width)
        self.token_grid = token_grid
        self.position_scale_raw = nn.Parameter(torch.tensor(0.0))
        dim = 4 * width
        self.head = nn.Sequential(
            nn.Linear(4 * dim + 2, dim),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(dim, 1),
        )

    @staticmethod
    def _tokens(features: torch.Tensor) -> torch.Tensor:
        tokens = features.flatten(2).transpose(1, 2)
        return F.normalize(tokens, dim=-1)

    def forward(self, cc: torch.Tensor, mlo: torch.Tensor) -> torch.Tensor:
        if cc.shape != mlo.shape:
            raise ValueError(f"CC and MLO shapes differ: {cc.shape} vs {mlo.shape}")
        cc_features = self.encoder(cc)
        mlo_features = self.encoder(mlo)
        cc_global = cc_features.mean(dim=(-2, -1))
        mlo_global = mlo_features.mean(dim=(-2, -1))

        # Bound the quadratic token-matching cost for 512x512 mammograms.
        cc_tokens = F.adaptive_avg_pool2d(cc_features, self.token_grid)
        mlo_tokens = F.adaptive_avg_pool2d(mlo_features, self.token_grid)
        similarity = torch.bmm(
            self._tokens(cc_tokens), self._tokens(mlo_tokens).transpose(1, 2)
        )
        # After chest-wall canonicalization, AP position is the horizontal axis.
        # Penalize matches that are visually similar but occur at incompatible AP
        # locations; the positive scale is learned from real/mismatched pairs.
        x = torch.linspace(0, 1, self.token_grid, device=similarity.device)
        x = x.repeat(self.token_grid)
        position_distance = (x[:, None] - x[None, :]).abs()
        position_scale = F.softplus(self.position_scale_raw)
        similarity = similarity - position_scale * position_distance
        local = torch.stack(
            [similarity.max(dim=2).values.mean(dim=1), similarity.max(dim=1).values.mean(dim=1)],
            dim=1,
        )
        pair = torch.cat(
            [cc_global, mlo_global, (cc_global - mlo_global).abs(), cc_global * mlo_global, local],
            dim=1,
        )
        return self.head(pair).squeeze(1)

