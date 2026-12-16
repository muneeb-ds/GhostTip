"""Evaluation metrics: stroke mask, reconstruction MSE, character / word / sentence accuracy."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def stroke_f1(probs: np.ndarray, target: np.ndarray, threshold: float = 0.5) -> float:
    """Frame-level F1 of predicted stroke mask against the binary target."""
    p = (np.asarray(probs) > threshold).astype(np.int64).ravel()
    t = (np.asarray(target) > 0.5).astype(np.int64).ravel()
    tp = int(((p == 1) & (t == 1)).sum())
    fp = int(((p == 1) & (t == 0)).sum())
    fn = int(((p == 0) & (t == 1)).sum())
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def recon_mse(pred: np.ndarray, target: np.ndarray, length: np.ndarray | None = None) -> float:
    """Mean squared error in the normalized 20x20 character box (mean over valid frames)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if length is None:
        return float(np.mean((pred - target) ** 2))
    sq = ((pred - target) ** 2).mean(axis=-1)  # [N,T]
    total = 0.0
    count = 0
    for i, ln in enumerate(length):
        total += float(sq[i, : int(ln)].sum())
        count += int(ln)
    return total / max(count, 1)


def character_accuracy(pred: Sequence[str], truth: Sequence[str]) -> float:
    """Fraction of positions where predicted and true characters match exactly."""
    if not pred:
        return 0.0
    n = min(len(pred), len(truth))
    correct = sum(1 for a, b in zip(pred[:n], truth[:n]) if a == b)
    return correct / max(len(truth), 1)


def char_error_rate(pred: str, truth: str) -> float:
    """Levenshtein distance divided by len(truth)."""
    if not truth:
        return 0.0 if not pred else 1.0
    prev = list(range(len(pred) + 1))
    for i, tc in enumerate(truth, start=1):
        cur = [i] + [0] * len(pred)
        for j, pc in enumerate(pred, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (tc != pc))
        prev = cur
    return prev[-1] / len(truth)


def word_accuracy(pred: Sequence[str], truth: Sequence[str]) -> float:
    """Fraction of words recovered exactly."""
    if not truth:
        return 0.0
    return sum(1 for a, b in zip(pred, truth) if a == b) / len(truth)


def sentence_accuracy(pred: Sequence[str], truth: Sequence[str]) -> float:
    """Fraction of sentences (here: whole sequences) recovered exactly."""
    if not truth:
        return 0.0
    return sum(1 for a, b in zip(pred, truth) if a == b) / len(truth)
