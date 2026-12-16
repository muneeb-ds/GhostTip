"""Bidirectional-LSTM trajectory reconstructor (pipeline stage 2).

HW-Spy-style pipeline: per-frame features ``[B, T, in_ch]`` (pen-tail signal
and/or stroke-mask posteriors) -> predicted hidden tip coordinates
``[B, T, 2]``. Outputs are linear and unbounded; training targets are the
hidden tip in the same (centred, scaled) camera frame as the input, see
``hh.schema.RECON_UNIT``.

Architecture: a trainable linear FIR skip ``Conv1d(in_ch -> 2, k=3)``
(initialised in closed form with the least-squares affine tail->tip map, it
learns the affine part plus temporal smoothing/denoising directly), followed
by a stack of bidirectional ``nn.LSTM`` layers (one per entry of ``hidden``),
dropout between layers, and a final ``Linear(2 * hidden[-1] -> 2)`` head that
predicts the non-linear residual. Handles any ``T >= 1``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class TrajReconstructor(nn.Module):
    """Stacked bidirectional LSTM regressor: ``[B, T, in_ch]`` -> ``[B, T, 2]``.

    Args:
        in_ch: number of input feature channels per frame.
        hidden: hidden size of each stacked bidirectional LSTM layer; the
            final head reads ``2 * hidden[-1]`` features (forward+backward).
        dropout: dropout applied between LSTM layers.
    """

    def __init__(
        self,
        in_ch: int = 2,
        hidden: tuple[int, ...] = (64, 64, 128),
        dropout: float = 0.2,
    ):
        super().__init__()
        if len(hidden) == 0:
            raise ValueError("hidden must contain at least one hidden size")
        self.in_ch = in_ch
        self.hidden = tuple(hidden)
        self.dropout = dropout

        self.proj = nn.Linear(in_ch, self.hidden[0])

        self.lstm_layers = nn.ModuleList()
        self.layer_drops = nn.ModuleList()
        prev = self.hidden[0]
        for i, h in enumerate(self.hidden):
            self.lstm_layers.append(
                nn.LSTM(prev, h, batch_first=True, bidirectional=True)
            )
            if i < len(self.hidden) - 1:
                self.layer_drops.append(nn.Dropout(dropout))
            prev = 2 * h

        self.head = nn.Linear(2 * self.hidden[-1], 2)
        # The tail->tip map is approximately affine for a fixed session (parallax offset +
        # perspective scaling) and the observed tail is noisy, so a linear FIR skip handles
        # the affine map + low-pass denoising, and the LSTM learns the non-linear residual.
        self.skip = nn.Conv1d(in_ch, 2, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``[B, T, in_ch]`` -> predicted tip coordinates ``[B, T, 2]``."""
        if x.dim() != 3:
            raise ValueError(f"expected [B, T, in_ch], got shape {tuple(x.shape)}")
        if x.size(2) != self.in_ch:
            raise ValueError(
                f"expected in_ch={self.in_ch}, got {x.size(2)} channels"
            )
        h = self.proj(x)
        last = len(self.lstm_layers) - 1
        for i, lstm in enumerate(self.lstm_layers):
            h, _ = lstm(h)  # [B, T, 2 * hidden[i]]
            if i < last:
                h = self.layer_drops[i](h)
        skip_out = self.skip(x.transpose(1, 2)).transpose(1, 2)  # [B, T, 2]
        return self.head(h) + skip_out  # [B, T, 2]
