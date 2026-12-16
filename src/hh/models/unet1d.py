"""1D U-Net for per-frame stroke-mask prediction (pipeline stage 1).

HW-Spy-style pipeline: observed pen-tail features ``[B, T, in_ch]`` ->
per-frame stroke logits ``[B, T]`` (pen on paper vs. in air).

The network is length-agnostic: the time axis is internally zero-padded on
the right to a multiple of ``2 ** depth`` so every down/up-sampling step is
exact, then the output logits are cropped back to the original length.

Channel widths are ``base`` at level 0 and capped at ``2 * base`` for deeper
levels, which keeps the default (``base=32``, ``depth=3``) model at roughly
90k parameters.
"""
from __future__ import annotations


import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _num_groups(channels: int) -> int:
    """Largest group count (<= 8) that divides ``channels``."""
    return math.gcd(8, channels)


class _TimeGroupNorm(nn.Module):
    """GroupNorm whose statistics are pooled over channels *and valid time steps* only.

    Pooling over time lets the network normalise each layer by the whole sequence's
    activity level (which is what makes "pen in the air" frames stand out as quiet gaps
    between writing bursts).  Unlike a plain GroupNorm, right-padding never enters the
    statistics, so a sequence gets the same output whether or not it was padded in a batch.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.groups = _num_groups(channels)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        B, C, T = x.shape
        G = self.groups
        h = x.reshape(B, G, C // G, T)
        if valid is None:
            mean = h.mean(dim=(2, 3), keepdim=True)
            var = h.var(dim=(2, 3), unbiased=False, keepdim=True)
        else:
            m = valid.to(x.dtype)[:, None, None, :]  # [B, 1, 1, T]
            denom = (m.sum(dim=(2, 3), keepdim=True) * (C // G)).clamp_min(1.0)
            mean = (h * m).sum(dim=(2, 3), keepdim=True) / denom
            var = (((h - mean) ** 2) * m).sum(dim=(2, 3), keepdim=True) / denom
        out = ((h - mean) / torch.sqrt(var + self.eps)).reshape(B, C, T)
        return out * self.weight[None, :, None] + self.bias[None, :, None]


class _ConvBlock(nn.Module):
    """conv1d(k=3, pad=1) -> masked time-pooled GroupNorm -> GELU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm = _TimeGroupNorm(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        return self.act(self.norm(self.conv(x), valid))


class StrokeUNet1D(nn.Module):
    """1D U-Net: ``[B, T, in_ch]`` -> logits ``[B, T]``.

    Encoder: ``depth`` blocks of conv(k=3, pad=1) + masked GroupNorm + GELU followed
    by max-pool(2). Bottleneck: one more conv block. Decoder mirrors the
    encoder with nearest-neighbour upsample + skip concatenation + conv block.
    A final 1x1 conv maps to a single logits channel.

    Works for any ``T >= 1``: T is padded up to a multiple of ``2 ** depth``
    (zeros on the right) and the logits are cropped back afterwards.
    """

    def __init__(self, in_ch: int = 2, base: int = 32, depth: int = 3):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.in_ch = in_ch
        self.depth = depth
        # Channels per level: base at the first level, capped at 2*base below.
        chans = [base] + [2 * base] * (depth - 1)
        self.chans = chans

        self.downs = nn.ModuleList(
            _ConvBlock(prev, c) for prev, c in zip([in_ch] + chans[:-1], chans)
        )
        self.bottleneck = _ConvBlock(chans[-1], chans[-1])
        # Decoder block j (deepest first) concatenates the upsampled features
        # (channels of the previous decoder level / bottleneck) with skip_j.
        ups_spec: list[tuple[int, int]] = []
        prev = chans[-1]  # bottleneck output channels
        for c in reversed(chans):
            ups_spec.append((prev + c, c))
            prev = c
        self.ups = nn.ModuleList(_ConvBlock(i, o) for i, o in ups_spec)
        self.head = nn.Conv1d(chans[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """x: ``[B, T, in_ch]`` -> logits ``[B, T]``.

        ``lengths`` (optional, ``[B]``) gives each sample's valid length so that zero
        padding on the right never enters the normalisation statistics.
        """
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, in_ch], got shape {tuple(x.shape)}")
        if x.size(2) != self.in_ch:
            raise ValueError(
                f"expected in_ch={self.in_ch}, got {x.size(2)} channels"
            )
        t_len = x.size(1)
        pad = (-t_len) % (2 ** self.depth)

        h = x.transpose(1, 2)  # [B, C, T]
        valid = None
        if lengths is not None:
            lens = torch.as_tensor(lengths, device=x.device).long().clamp(max=t_len)
            valid = torch.arange(t_len, device=x.device)[None, :] < lens[:, None]  # [B, T]
        if pad:
            h = F.pad(h, (0, pad))  # zero-pad the time axis on the right
            if valid is not None:
                valid = F.pad(valid, (0, pad), value=False)

        skips: list[torch.Tensor] = []
        skip_valid: list[torch.Tensor | None] = []
        for down in self.downs:
            h = down(h, valid)
            skips.append(h)
            skip_valid.append(valid)
            h = F.max_pool1d(h, kernel_size=2)
            if valid is not None:
                # a pooled step is valid if either of its two children is
                valid = F.max_pool1d(valid.float().unsqueeze(1), kernel_size=2).squeeze(1) > 0.5

        h = self.bottleneck(h, valid)

        for up, skip, sv in zip(self.ups, reversed(skips), reversed(skip_valid)):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = torch.cat([h, skip], dim=1)
            h = up(h, sv)

        h = self.head(h)[:, 0, :t_len]  # 1x1 conv to 1 channel, crop to T -> [B, T]
        return h
