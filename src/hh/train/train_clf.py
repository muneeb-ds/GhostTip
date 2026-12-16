"""Train the small transformer character classifier on isolated normalized tip trajectories.

In deployment the classifier consumes trajectories produced by the reconstructor, which are
noisier than the clean ``normalize_tip`` ground truth.  To make the classifier robust to
that, training mixes clean ground-truth boxes, boxes reconstructed by the trained
``recon_lstm.pt`` (when present next to the output path / passed explicitly) and boxes with
synthetic temporally-correlated shape noise.

Deliberately *not* here: any use of ``recon_lstm.pt`` at evaluation time -- validation
accuracy is reported both on clean tips and on reconstructed tips.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..models.char_transformer import CharTransformer
from ..schema import BOX_CENTER, BOX_HALF, FRAME_CENTER_T, NUM_CLASSES, RECON_UNIT
from ..synth.dataset import load_dataset
from ..torch_data import IsolatedDataset, train_val_split
from .common import load_checkpoint, resolve_device, save_checkpoint, set_seed

DEFAULT_CONFIG = {
    "num_classes": NUM_CLASSES,
    "in_ch": 2,
    "d_model": 64,
    "n_heads": 4,
    "n_layers": 3,
    "ff_mult": 4,
    "dropout": 0.1,
}


def build_clf_model(config: dict | None = None) -> CharTransformer:
    return CharTransformer(**{**DEFAULT_CONFIG, **(config or {})})


def normalize_tip_torch(x: torch.Tensor, center: float = BOX_CENTER, half: float = BOX_HALF) -> torch.Tensor:
    """Torch batch version of :func:`hh.schema.normalize_tip` for ``[B, T, 2]`` inputs."""
    lo = x.min(dim=1).values
    hi = x.max(dim=1).values
    span = (hi - lo).amax(dim=1, keepdim=True)  # [B, 1]
    scale = torch.where(span > 1e-6, (2.0 * half) / span.clamp_min(1e-12), torch.ones_like(span))
    mid = (lo + hi) / 2.0
    return (x - mid[:, None, :]) * scale[:, None, :] + center


def _augment_shape_noise(x: torch.Tensor, max_sigma: float = 3.0, prob: float = 0.5,
                         kernel_sigma: float = 4.5) -> torch.Tensor:
    """Add temporally-correlated noise shaped like reconstruction error.

    The reconstructor's output (after ``normalize_tip``) differs from the ground-truth box
    trajectory by a slowly varying wiggle (normalised-space std ~2, autocorrelation ~0.5 at
    a lag of 8 of the 96 steps).  Training the classifier on clean tips only makes it
    brittle to that wiggle, so half of every batch gets synthetic low-frequency noise of the
    same character.
    """
    B, T, C = x.shape
    noise = torch.randn_like(x)
    if T >= 9:
        half = int(min(13, max(2, round(3.0 * kernel_sigma))))
        t = torch.arange(-half, half + 1, dtype=x.dtype, device=x.device)
        w = torch.exp(-0.5 * (t / kernel_sigma) ** 2)
        w = w / w.pow(2).sum().sqrt()  # unit-variance convolution kernel
        kk = w.view(1, 1, -1).repeat(C, 1, 1)
        noise = F.conv1d(noise.transpose(1, 2), kk, padding=half, groups=C).transpose(1, 2)
    sigma = torch.rand(B, 1, 1, device=x.device, dtype=x.dtype) * max_sigma
    gate = (torch.rand(B, 1, 1, device=x.device, dtype=x.dtype) < prob).to(x.dtype)
    return x + noise * sigma * gate


def reconstruct_tip_boxes(recon_model, batch, device) -> torch.Tensor:
    """Run the reconstructor on a batch's tails -> ``normalize_tip`` boxes ``[B, T, 2]``."""
    center = torch.tensor(FRAME_CENTER_T, device=device, dtype=torch.float32)
    tail = (batch["tail"].to(device) - center) / RECON_UNIT
    tip_frame = recon_model(tail) * RECON_UNIT + center
    return normalize_tip_torch(tip_frame)


def _loss(model, batch, device, augment: bool = False, recon_model=None, recon_prob: float = 0.5):
    tip = batch["tip"].to(device)
    if recon_model is not None and recon_prob > 0.0:
        with torch.no_grad():
            rc = reconstruct_tip_boxes(recon_model, batch, device)
            gate = (torch.rand(tip.shape[0], 1, 1, device=device) < recon_prob).to(tip.dtype)
            tip = gate * rc + (1.0 - gate) * tip
    if augment:
        tip = _augment_shape_noise(tip, max_sigma=2.5, prob=0.3)
    logits = model(tip)
    return F.cross_entropy(logits, batch["label"].to(device)), logits


@torch.no_grad()
def evaluate(model, loader, device, noisy: bool = False, recon_model=None) -> float:
    model.eval()
    correct, total = 0, 0
    gen_state = torch.get_rng_state()
    torch.manual_seed(1234)
    for batch in loader:
        if recon_model is not None and noisy:
            tip = reconstruct_tip_boxes(recon_model, batch, device)
        else:
            tip = batch["tip"].to(device)
            if noisy:
                tip = _augment_shape_noise(tip, max_sigma=2.0, prob=1.0)
        logits = model(tip)
        correct += int((logits.argmax(-1).cpu() == batch["label"]).sum().item())
        total += int(batch["label"].shape[0])
    torch.set_rng_state(gen_state)
    return correct / max(total, 1)


def _load_recon(path: Path, device):
    from .train_recon import build_recon_model

    if not path.exists():
        return None
    state, cfg = load_checkpoint(path)
    m = build_recon_model({k: v for k, v in cfg.items() if k in ("in_ch", "hidden", "dropout")})
    m.load_state_dict(state)
    return m.to(device).eval()


def train(
    data_path: str = "data/synth/isolated.npz",
    out_path: str = "artifacts/char_transformer.pt",
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 1e-3,
    val_frac: float = 0.15,
    seed: int = 0,
    device_name: str | None = None,
    verbose: bool = True,
    recon_path: str | None = None,
    recon_prob: float = 0.5,
) -> dict:
    set_seed(seed)
    device = resolve_device(device_name)
    ds = IsolatedDataset(load_dataset(data_path))
    tr_idx, va_idx = train_val_split(len(ds), val_frac)
    tr_loader = DataLoader(Subset(ds, tr_idx.tolist()), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(Subset(ds, va_idx.tolist()), batch_size=batch_size, shuffle=False)

    rp = Path(recon_path) if recon_path is not None else Path(out_path).parent / "recon_lstm.pt"
    recon = _load_recon(rp, device)
    if verbose:
        print(f"[clf] recon stacking: {'on (' + str(rp) + ')' if recon is not None else 'off'}")

    model = build_clf_model(DEFAULT_CONFIG).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best_score, best_state = -1.0, None
    best_metrics = {}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        running, n = 0.0, 0
        for batch in tr_loader:
            opt.zero_grad()
            loss, _ = _loss(model, batch, device, augment=True, recon_model=recon, recon_prob=recon_prob)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            n += 1
        sched.step()
        val_acc = evaluate(model, va_loader, device)
        val_noisy = evaluate(model, va_loader, device, noisy=True)
        val_recon = evaluate(model, va_loader, device, noisy=True, recon_model=recon) if recon is not None else val_noisy
        score = 0.5 * (val_acc + val_recon)  # clean tips + reconstructor output
        history.append({"epoch": epoch, "train_loss": running / max(n, 1), "val_acc": val_acc,
                        "val_acc_noisy": val_noisy, "val_acc_recon": val_recon, "sec": time.time() - t0})
        if verbose:
            print(f"[clf] epoch {epoch:02d} loss {running / max(n, 1):.4f} val_acc {val_acc:.4f} "
                  f"noisy {val_noisy:.4f} recon {val_recon:.4f} ({time.time() - t0:.1f}s)")
        if score > best_score:
            best_score = score
            best_metrics = {"val_acc": val_acc, "val_acc_noisy": val_noisy, "val_acc_recon": val_recon}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    save_checkpoint(out_path, model, {**DEFAULT_CONFIG, **best_metrics, "selection_score": best_score,
                                       "metrics": history})
    if verbose:
        print(f"[clf] best score {best_score:.4f} {best_metrics} -> {out_path}")
    return {"val_acc": best_score, **best_metrics, "history": history}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/synth/isolated.npz")
    ap.add_argument("--out", default="artifacts/char_transformer.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recon", default=None, help="reconstructor checkpoint for stacked training")
    ap.add_argument("--recon-prob", type=float, default=0.5)
    a = ap.parse_args(argv)
    train(a.data, a.out, a.epochs, a.batch, a.lr, a.val_frac, a.seed, recon_path=a.recon, recon_prob=a.recon_prob)


if __name__ == "__main__":
    main()
