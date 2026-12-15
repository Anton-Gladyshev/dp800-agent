"""Additive spatial gates on the encoder skips of an SMP 0.5 U-Net."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    """Use coarse decoder context to weight each pixel of a finer encoder skip."""

    def __init__(self, skip_channels: int, decoder_channels: int):
        super().__init__()
        hidden = max(1, min(32, skip_channels // 2, decoder_channels // 2))
        self.skip_projection = nn.Conv2d(skip_channels, hidden, 1, bias=False)
        self.decoder_projection = nn.Conv2d(decoder_channels, hidden, 1)
        self.score = nn.Conv2d(hidden, 1, 1)

    def forward(self, skip: torch.Tensor, decoder: torch.Tensor) -> torch.Tensor:
        context = F.interpolate(self.decoder_projection(decoder), size=skip.shape[-2:],
                                mode="bilinear", align_corners=False)
        scores = self.score(F.relu(self.skip_projection(skip) + context))
        return skip * scores.sigmoid()


class AttentionDecoder(nn.Module):
    """Reuse the original SMP center and blocks, including their weights and state-dict keys."""

    def __init__(self, decoder: nn.Module, encoder_channels):
        super().__init__()
        self.center = decoder.center
        self.blocks = decoder.blocks
        # Encoder outputs include the original input and the bottleneck, neither is a skip.
        skips = list(encoder_channels[1:-1])[::-1]
        if len(skips) + 1 != len(self.blocks):
            raise ValueError("Unexpected SMP U-Net encoder/decoder depth")
        self.gates = nn.ModuleDict()
        for i, channels in enumerate(skips):
            if channels:
                # The first SMP block convolution receives [upsampled decoder, skip].
                decoder_channels = self.blocks[i].conv1[0].in_channels - channels
                self.gates[str(i)] = AttentionGate(channels, decoder_channels)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        x = self.center(features[-1])
        for i, block in enumerate(self.blocks):
            target = features[-i - 2]
            skip = self.gates[str(i)](target, x) if str(i) in self.gates else None
            x = block(x, *target.shape[-2:], skip_connection=skip)
        return x
