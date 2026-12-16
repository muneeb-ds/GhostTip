"""CharTransformer: character classification from a pen-tail sequence.

HW-Spy-style pipeline stage 3: a (segmented) tail feature sequence
``[B, T, in_ch]`` -> logits ``[B, num_classes]`` over ``hh.schema.CHARSET``
(72 classes by default: A-Z, a-z, 0-9 and 10 symbols).

Architecture: linear input projection -> sinusoidal positional encoding
(registered buffer, computed on the fly if ``T`` exceeds the buffer) ->
``nn.TransformerEncoder`` (pre-norm, GELU, batch-first) -> multi-scale 1D conv
head (parallel Conv1d k=3/5/7, length-preserving padding, GELU, concat) ->
global average + max pooling over time -> dropout -> linear classifier.

Deterministic in eval mode; supports arbitrary ``T >= 1``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from hh.schema import NUM_CLASSES

# Length of the registered sinusoidal positional-encoding buffer. Longer
# sequences fall back to computing the same encoding on the fly.
_MAX_POS_LEN = 4096


def _sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    """Standard sinusoidal positional encodings, shape ``[max_len, d_model]``."""
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)  # [L, 1]
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)
    )
    ang = pos * inv_freq.unsqueeze(0)  # [L, ceil(d_model / 2)]
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang[:, : d_model // 2])
    return pe


class CharTransformer(nn.Module):
    """Transformer encoder + multi-scale conv head: ``[B, T, in_ch]`` ->
    ``[B, num_classes]`` logits."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_ch: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        ff_mult: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.num_classes = num_classes
        self.d_model = d_model
        self.in_ch = in_ch

        self.in_proj = nn.Linear(in_ch, d_model)
        self.register_buffer(
            "pos_enc", _sinusoidal_pe(_MAX_POS_LEN, d_model), persistent=True
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )

        # Multi-scale 1D conv head: parallel convs with length-preserving
        # padding; outputs are concatenated (3 * d_model channels).
        self.conv_k3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.conv_k5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.conv_k7 = nn.Conv1d(d_model, d_model, kernel_size=7, padding=3)

        self.post_dropout = nn.Dropout(dropout)
        # avg + max pooling over time doubles the channel count.
        self.classifier = nn.Linear(6 * d_model, num_classes)

    def _positional(self, t_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Sinusoidal PE for the first ``t_len`` positions."""
        if t_len <= self.pos_enc.size(0):
            pe = self.pos_enc[:t_len]
        else:
            pe = _sinusoidal_pe(t_len, self.d_model)
        return pe.to(device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``[B, T, in_ch]`` -> class logits ``[B, num_classes]``."""
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, in_ch], got shape {tuple(x.shape)}")
        if x.size(2) != self.in_ch:
            raise ValueError(
                f"expected in_ch={self.in_ch}, got {x.size(2)} channels"
            )
        t_len = x.size(1)

        h = self.in_proj(x)  # [B, T, d_model]
        h = h + self._positional(t_len, h.device, h.dtype)
        h = self.encoder(h)  # [B, T, d_model]

        h = h.transpose(1, 2)  # [B, d_model, T]
        multi = torch.cat(
            [F.gelu(conv(h)) for conv in (self.conv_k3, self.conv_k5, self.conv_k7)],
            dim=1,
        )  # [B, 3 * d_model, T]

        pooled = torch.cat(
            [multi.mean(dim=2), multi.max(dim=2).values], dim=1
        )  # [B, 6 * d_model]
        return self.classifier(self.post_dropout(pooled))  # [B, num_classes]
