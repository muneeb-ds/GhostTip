"""Torch dataset wrappers around the synthetic npz datasets."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class IsolatedDataset(Dataset):
    """Isolated-character dataset: tail, tip, mask, label, length."""

    def __init__(self, ds: dict[str, np.ndarray]):
        self.tail = ds["tail"].astype(np.float32)
        self.tip = ds["tip"].astype(np.float32)
        # hidden tip in the same absolute frame as the tail (reconstruction target)
        self.tip_frame = ds["tip_frame"].astype(np.float32) if "tip_frame" in ds else self.tip
        self.mask = ds["mask"].astype(np.float32)
        self.label = ds["label"].astype(np.int64)
        self.length = ds["length"].astype(np.int64)

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "tail": torch.from_numpy(self.tail[i]),
            "tip": torch.from_numpy(self.tip[i]),
            "tip_frame": torch.from_numpy(self.tip_frame[i]),
            "mask": torch.from_numpy(self.mask[i]),
            "label": torch.tensor(self.label[i], dtype=torch.long),
            "length": torch.tensor(self.length[i], dtype=torch.long),
        }


class WordDataset(Dataset):
    """Continuous-word dataset: tail, mask, char_at, text, length."""

    def __init__(self, ds: dict[str, np.ndarray]):
        self.tail = ds["tail"].astype(np.float32)
        self.mask = ds["mask"].astype(np.float32)
        self.char_at = ds["char_at"].astype(np.int64)
        self.text = ds["text"]
        self.length = ds["length"].astype(np.int64)

    def __len__(self) -> int:
        return len(self.text)

    def __getitem__(self, i: int) -> dict[str, object]:
        # Slice to the true sequence length: the batch collator pads from the item shapes,
        # so returning the full zero-padded arrays would make every "length" equal Tmax.
        ln = int(self.length[i])
        return {
            "tail": torch.from_numpy(self.tail[i, :ln]),
            "mask": torch.from_numpy(self.mask[i, :ln]),
            "char_at": torch.from_numpy(self.char_at[i, :ln]),
            "text": str(self.text[i]),
            "length": torch.tensor(ln, dtype=torch.long),
        }


def train_val_split(n: int, val_frac: float = 0.15, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic random split (fixed seed) into train/validation indices.

    Random rather than "last N" because the isolated dataset is generated class by class.
    """
    n_val = max(1, int(round(n * val_frac)))
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[:-n_val]), np.sort(order[-n_val:])
