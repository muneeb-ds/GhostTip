"""Shared helpers for training scripts: seeding, checkpoint I/O, device selection."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(name: str | None = None) -> torch.device:
    name = name or os.environ.get("HH_DEVICE", "cpu")
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": dict(config)}, path)


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[dict, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=True)
    return ckpt["state_dict"], ckpt["config"]


def pad_collate_1d(batch: list[dict], key: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad ``batch[i][key]`` ([T_i] or [T_i, C]) to the batch max length; return (padded, lengths)."""
    lengths = torch.tensor([int(b[key].shape[0]) for b in batch], dtype=torch.long)
    tmax = int(lengths.max())
    tail_shape = tuple(batch[0][key].shape[1:])
    out = torch.zeros((len(batch), tmax, *tail_shape), dtype=torch.float32)
    for i, b in enumerate(batch):
        t = int(lengths[i])
        out[i, :t] = b[key][:t]
    return out, lengths
