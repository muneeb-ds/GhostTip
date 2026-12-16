"""Train the 1D U-Net stroke-mask predictor on the continuous-word synthetic dataset."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..features import FEATURE_DIM, motion_features_batch
from ..models.unet1d import StrokeUNet1D
from ..synth.dataset import load_dataset
from ..torch_data import WordDataset, train_val_split
from .common import load_checkpoint, pad_collate_1d, resolve_device, save_checkpoint, set_seed

DEFAULT_CONFIG = {"in_ch": FEATURE_DIM, "base": 32, "depth": 3}


def build_stroke_model(config: dict | None = None) -> StrokeUNet1D:
    return StrokeUNet1D(**{**DEFAULT_CONFIG, **(config or {})})


def _batch_loss(model, batch, device):
    tail, lengths = pad_collate_1d(batch, "tail")
    target, _ = pad_collate_1d(batch, "mask")
    tail = torch.from_numpy(motion_features_batch(tail, lengths)).to(device)
    target = target.to(device)
    logits = model(tail, lengths)
    valid = torch.arange(logits.shape[1], device=device)[None, :] < lengths.to(device)[:, None]
    loss = F.binary_cross_entropy_with_logits(logits[valid], target[valid])
    return loss, logits, target, valid


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    tp = fp = fn = 0
    for batch in loader:
        _, logits, target, valid = _batch_loss(model, batch, device)
        pred = (torch.sigmoid(logits) > 0.5) & valid
        tgt = (target > 0.5) & valid
        tp += int((pred & tgt).sum().item())
        fp += int((pred & ~tgt).sum().item())
        fn += int((~pred & tgt).sum().item())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom else 0.0


def train(
    data_path: str = "data/synth/words.npz",
    out_path: str = "artifacts/stroke_unet.pt",
    epochs: int = 12,
    batch_size: int = 16,
    lr: float = 2e-3,
    val_frac: float = 0.15,
    seed: int = 0,
    device_name: str | None = None,
    verbose: bool = True,
) -> dict:
    set_seed(seed)
    device = resolve_device(device_name)
    ds = WordDataset(load_dataset(data_path))
    tr_idx, va_idx = train_val_split(len(ds), val_frac)
    tr_loader = DataLoader(Subset(ds, tr_idx.tolist()), batch_size=batch_size, shuffle=True, collate_fn=lambda b: b)
    va_loader = DataLoader(Subset(ds, va_idx.tolist()), batch_size=batch_size, shuffle=False, collate_fn=lambda b: b)

    model = build_stroke_model(DEFAULT_CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_f1, best_state = -1.0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        n = 0
        for batch in tr_loader:
            opt.zero_grad()
            loss, _, _, _ = _batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            n += 1
        sched.step()
        val_f1 = evaluate(model, va_loader, device)
        history.append({"epoch": epoch, "train_loss": running / max(n, 1), "val_f1": val_f1, "sec": time.time() - t0})
        if verbose:
            print(f"[stroke] epoch {epoch:02d} loss {running / max(n, 1):.4f} val_f1 {val_f1:.4f} ({time.time() - t0:.1f}s)")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    save_checkpoint(out_path, model, {**DEFAULT_CONFIG, "val_f1": best_f1, "metrics": history})
    if verbose:
        print(f"[stroke] best val_f1 {best_f1:.4f} -> {out_path}")
    return {"val_f1": best_f1, "history": history}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/synth/words.npz")
    ap.add_argument("--out", default="artifacts/stroke_unet.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    train(a.data, a.out, a.epochs, a.batch, a.lr, a.val_frac, a.seed)


if __name__ == "__main__":
    main()
