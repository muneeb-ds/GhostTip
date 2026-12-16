"""End-to-end decoding: pen-tail track -> stroke probs -> segmentation -> reconstruction -> characters."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..features import motion_features
from ..schema import CHARSET, FRAME_CENTER_T, RECON_UNIT, normalize_tip
from .segment import segment_characters

# Isolated-character models were trained on trajectories resampled to this many steps.
CLF_STEPS = 96


def resample_sequence(xy: np.ndarray, n: int) -> np.ndarray:
    """Linear temporal resampling of a ``[T, C]`` sequence to exactly ``n`` steps."""
    xy = np.asarray(xy, dtype=np.float32)
    if len(xy) == 0:
        return np.zeros((n, xy.shape[1] if xy.ndim == 2 else 2), dtype=np.float32)
    if len(xy) == 1:
        return np.repeat(xy, n, axis=0).astype(np.float32)
    idx = np.linspace(0.0, len(xy) - 1, n)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, len(xy) - 1)
    w = (idx - lo)[:, None].astype(np.float32)
    return ((1.0 - w) * xy[lo] + w * xy[hi]).astype(np.float32)


def fill_nans(tail: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaN gaps (tracker dropouts) in a ``[T, 2]`` track."""
    tail = np.asarray(tail, dtype=np.float32).copy()
    bad = ~np.isfinite(tail).all(axis=1)
    if bad.all():
        raise ValueError("pen-tail track has no valid frames")
    if bad.any():
        good = np.where(~bad)[0]
        t = np.arange(len(tail))
        for c in range(tail.shape[1]):
            tail[bad, c] = np.interp(t[bad], good, tail[good, c])
    return tail


def _noop_progress(stage: str, info: dict) -> None:
    """Default no-op progress callback (keeps ``predict`` signature stable)."""


@dataclass
class Prediction:
    raw_text: str
    text: str
    labels: list[int]
    probs: list[float]
    segments: list[tuple[int, int]]
    stroke_prob: np.ndarray
    tip: np.ndarray
    # Camera-frame reconstructed tip [T, 2], NaN outside segments. The ``tip``
    # field above stays the 20x20 character-box trajectory (unchanged).
    tip_frame: np.ndarray | None = None


class Inferencer:
    """Loads the three trained artifacts and runs the full pipeline on one pen-tail track."""

    def __init__(self, stroke_model, recon_model, clf_model, device: str | torch.device = "cpu", corrector=None):
        self.device = torch.device(device)
        self.stroke_model = stroke_model.to(self.device).eval()
        self.recon_model = recon_model.to(self.device).eval()
        self.clf_model = clf_model.to(self.device).eval()
        self.corrector = corrector

    @classmethod
    def from_artifacts(cls, artifacts_dir: str | Path = "artifacts", device: str = "cpu", corrector=None) -> "Inferencer":
        from ..train.common import load_checkpoint
        from ..train.train_clf import build_clf_model
        from ..train.train_recon import build_recon_model
        from ..train.train_stroke import build_stroke_model

        d = Path(artifacts_dir)
        stroke_sd, stroke_cfg = load_checkpoint(d / "stroke_unet.pt")
        recon_sd, recon_cfg = load_checkpoint(d / "recon_lstm.pt")
        clf_sd, clf_cfg = load_checkpoint(d / "char_transformer.pt")

        stroke = build_stroke_model({k: v for k, v in stroke_cfg.items() if k in ("in_ch", "base", "depth")})
        recon = build_recon_model({k: v for k, v in recon_cfg.items() if k in ("in_ch", "hidden", "dropout")})
        clf = build_clf_model({k: v for k, v in clf_cfg.items() if k in ("num_classes", "in_ch", "d_model", "n_heads", "n_layers", "ff_mult", "dropout")})
        stroke.load_state_dict(stroke_sd)
        recon.load_state_dict(recon_sd)
        clf.load_state_dict(clf_sd)

        if corrector is None:
            from .lm import SpellCorrector

            corrector = SpellCorrector()
        return cls(stroke, recon, clf, device=device, corrector=corrector)

    @torch.no_grad()
    def predict(
        self,
        tail: np.ndarray,
        *,
        spell: bool = True,
        segments: list[tuple[int, int]] | None = None,
        progress: Callable[[str, dict], None] | None = None,
    ) -> Prediction:
        if progress is None:
            progress = _noop_progress
        tail = fill_nans(tail)
        x = torch.from_numpy(motion_features(tail))[None].to(self.device)
        stroke_prob = torch.sigmoid(self.stroke_model(x))[0].cpu().numpy()
        progress("stroke", {"steps": len(tail), "pen_down_frac": float(np.mean(stroke_prob > 0.5))})
        if segments is None:
            segments = segment_characters(tail, stroke_prob)
        progress("segment", {"count": len(segments), "segments": segments})

        labels: list[int] = []
        probs: list[float] = []
        full_tip = np.full((len(tail), 2), np.nan, dtype=np.float32)
        full_tip_frame = np.full((len(tail), 2), np.nan, dtype=np.float32)
        for s, e in segments:
            # Tail coordinates are absolute (camera frame), so a segment needs no re-fitting:
            # resample to the training length, reconstruct the hidden tip in the same frame,
            # then normalise the reconstructed trajectory into the 20x20 character box.
            seg_tail = resample_sequence(tail[s:e], CLF_STEPS)
            seg = torch.from_numpy(seg_tail)[None].to(self.device)
            # reconstructor works on (tail - FRAME_CENTER) / RECON_UNIT
            seg_scaled = (seg - torch.tensor(FRAME_CENTER_T, device=self.device)) / RECON_UNIT
            tip_pred = self.recon_model(seg_scaled)[0].cpu().numpy() * RECON_UNIT + np.asarray(FRAME_CENTER_T, dtype=np.float32)
            tip_norm = normalize_tip(tip_pred)
            logits = self.clf_model(torch.from_numpy(tip_norm)[None].to(self.device))[0]
            p = torch.softmax(logits, dim=-1)
            conf, idx = torch.max(p, dim=-1)
            labels.append(int(idx.item()))
            probs.append(float(conf.item()))
            full_tip[s:e] = resample_sequence(tip_norm, e - s)
            full_tip_frame[s:e] = resample_sequence(tip_pred, e - s)

        raw = "".join(CHARSET[i] for i in labels)
        if spell and self.corrector is not None and raw:
            text = self.corrector.correct(raw)
        else:
            text = raw
        progress("recognise", {"count": len(labels), "mean_confidence": float(np.mean(probs)) if probs else 0.0})
        progress("spell", {"raw": raw, "corrected": text})
        return Prediction(
            raw_text=raw,
            text=text,
            labels=labels,
            probs=probs,
            segments=[(int(s), int(e)) for s, e in segments],
            stroke_prob=stroke_prob,
            tip=full_tip,
            tip_frame=full_tip_frame,
        )
