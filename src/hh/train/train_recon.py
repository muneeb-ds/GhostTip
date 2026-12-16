"""Train the BiLSTM pen-tail -> writing-plane trajectory reconstructor on isolated characters."""
from __future__ import annotations

import argparse
import time

import torch
from torch.utils.data import DataLoader, Subset

from ..models.recon import TrajReconstructor
from ..schema import FRAME_CENTER_T, RECON_UNIT
import numpy as np
from ..synth.dataset import load_dataset
from ..torch_data import IsolatedDataset, train_val_split
from .common import resolve_device, save_checkpoint, set_seed

DEFAULT_CONFIG = {"in_ch": 2, "hidden": [64, 64, 128], "dropout": 0.2}


def build_recon_model(config: dict | None = None) -> TrajReconstructor:
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    cfg["hidden"] = tuple(cfg["hidden"])
    return TrajReconstructor(**cfg)


def _loss(model, batch, device):
    center = torch.tensor(FRAME_CENTER_T, device=device, dtype=torch.float32)
    tail = (batch["tail"].to(device) - center) / RECON_UNIT
    tip = (batch["tip_frame"].to(device) - center) / RECON_UNIT  # centred hidden tip (same frame)
    mask = batch["mask"].to(device)
    length = batch["length"].to(device)
    pred = model(tail)
    valid = (torch.arange(pred.shape[1], device=device)[None, :] < length[:, None]).float()
    # weight pen-down frames a little higher, but reconstruct the whole tip path
    weight = valid * (1.0 + 0.5 * mask)
    sq = ((pred - tip) ** 2).mean(dim=-1)
    return (sq * weight).sum() / weight.sum().clamp_min(1.0), pred


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    total, count = 0.0, 0.0
    center = torch.tensor(FRAME_CENTER_T, dtype=torch.float32)
    for batch in loader:
        pred = model((batch["tail"].to(device) - center.to(device)) / RECON_UNIT).cpu()
        tip = (batch["tip_frame"] - center) / RECON_UNIT
        valid = (torch.arange(pred.shape[1])[None, :] < batch["length"][:, None]).float()
        sq = ((pred - tip) ** 2).mean(dim=-1) * valid
        total += float(sq.sum().item())
        count += float(valid.sum().item())
    # report MSE in frame-width^2 units (comparable across runs)
    return (total / max(count, 1.0)) * (RECON_UNIT ** 2)


def _init_affine(model, tail: np.ndarray, tip_frame: np.ndarray) -> None:
    center = np.asarray(FRAME_CENTER_T, dtype=np.float64)
    X = ((tail - center) / RECON_UNIT).reshape(-1, 2)
    Y = ((tip_frame - center) / RECON_UNIT).reshape(-1, 2)
    A = np.c_[X, np.ones(len(X))]
    coef, *_ = np.linalg.lstsq(A, Y, rcond=None)
    with torch.no_grad():
        # skip is Conv1d(in_ch -> 2, k=3): put the affine map on the centre tap
        model.skip.weight.zero_()
        model.skip.weight[:, :, 1].copy_(torch.from_numpy(coef[:2].T.astype(np.float32)))
        model.skip.bias.copy_(torch.from_numpy(coef[2].astype(np.float32)))
        torch.nn.init.zeros_(model.head.weight)
        torch.nn.init.zeros_(model.head.bias)


def train(
    data_path: str = "data/synth/isolated.npz",
    out_path: str = "artifacts/recon_lstm.pt",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_frac: float = 0.15,
    seed: int = 0,
    device_name: str | None = None,
    verbose: bool = True,
) -> dict:
    set_seed(seed)
    device = resolve_device(device_name)
    ds = IsolatedDataset(load_dataset(data_path))
    tr_idx, va_idx = train_val_split(len(ds), val_frac)
    tr_loader = DataLoader(Subset(ds, tr_idx.tolist()), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(Subset(ds, va_idx.tolist()), batch_size=batch_size, shuffle=False)

    model = build_recon_model(DEFAULT_CONFIG).to(device)
    # Closed-form affine initialisation of the linear skip: for a fixed pen/camera pose the
    # tail->tip map is nearly affine, and starting there avoids the optimizer plateau where
    # the network predicts the mean trajectory for many epochs.
    _init_affine(model, ds.tail[tr_idx], ds.tip_frame[tr_idx])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_mse, best_state = float("inf"), None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running, n = 0.0, 0
        for batch in tr_loader:
            opt.zero_grad()
            loss, _ = _loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            n += 1
        sched.step()
        val_mse = evaluate(model, va_loader, device)
        history.append({"epoch": epoch, "train_loss": running / max(n, 1), "val_mse": val_mse, "sec": time.time() - t0})
        if verbose:
            print(f"[recon] epoch {epoch:02d} loss {running / max(n, 1):.4f} val_mse {val_mse:.3e} ({time.time() - t0:.1f}s)")
        if val_mse < best_mse:
            best_mse = val_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    save_checkpoint(out_path, model, {**DEFAULT_CONFIG, "val_mse": best_mse, "metrics": history})
    if verbose:
        print(f"[recon] best val_mse {best_mse:.3e} -> {out_path}")
    return {"val_mse": best_mse, "history": history}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/synth/isolated.npz")
    ap.add_argument("--out", default="artifacts/recon_lstm.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    train(a.data, a.out, a.epochs, a.batch, a.lr, a.val_frac, a.seed)


if __name__ == "__main__":
    main()
