"""Per-frame motion features for the stroke-mask U-Net.

Pen-up (in-air) moves are long, fast, near-straight transitions; writing frames are slower
and more curved.  Feeding first/second differences to the U-Net makes that distinction much
easier than raw coordinates alone.

The whole feature block is *translation- and scale-normalised per sequence*: the trajectory
is centred on its own mean and divided by a robust radius.  Pen-on-paper is a question about
relative motion, so removing the absolute camera offset (and the frame magnification) makes
the stroke model independent of how large the writing appears in the frame -- and keeps the
inputs O(1) for the network.
"""
from __future__ import annotations

import numpy as np

FEATURE_DIM = 6


def motion_features(tail: np.ndarray) -> np.ndarray:
    """``[T, 2]`` pen-tail coordinates -> ``[T, 6]`` features ``(x, y, dx, dy, speed, accel)``.

    Coordinates are centred on the sequence mean and scaled by a robust radius
    (95th percentile distance from the mean), so identical strokes drawn at different
    frame positions or magnifications produce the same features.
    """
    xy = np.asarray(tail, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"expected [T, 2], got {xy.shape}")
    T = len(xy)
    centred = xy - xy.mean(axis=0, keepdims=True)
    radius = float(np.percentile(np.linalg.norm(centred, axis=1), 95.0)) if T else 0.0
    if not np.isfinite(radius) or radius <= 1e-12:
        radius = 1.0
    centred = centred / radius

    d1 = np.zeros_like(centred)
    d2 = np.zeros_like(centred)
    if T >= 2:
        d1[1:] = centred[1:] - centred[:-1]
        d1[0] = d1[1]
    if T >= 3:
        d2[1:-1] = centred[2:] - 2.0 * centred[1:-1] + centred[:-2]
        d2[0] = d2[1]
        d2[-1] = d2[-2]
    speed = np.linalg.norm(d1, axis=1, keepdims=True)
    accel = np.linalg.norm(d2, axis=1, keepdims=True)
    return np.concatenate([centred, d1, speed, accel], axis=1).astype(np.float32)


def motion_features_batch(tails, lengths) -> np.ndarray:
    """Batch version of :func:`motion_features` for padded ``[B, T, 2]`` sequences.

    Features are computed on each sequence's *valid* prefix only and zero-padded, so the
    padding never contaminates the per-sequence mean / radius.
    """
    import torch

    tails = torch.as_tensor(tails)
    B, T = tails.shape[0], tails.shape[1]
    out = np.zeros((B, T, FEATURE_DIM), dtype=np.float32)
    for i in range(B):
        ln = int(lengths[i]) if lengths is not None else T
        ln = max(1, min(ln, T))
        out[i, :ln] = motion_features(tails[i, :ln].numpy())
    return out
