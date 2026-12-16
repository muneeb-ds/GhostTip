"""Synthetic dataset construction (isolated characters + words).

``build_isolated_dataset`` renders every ``hh.schema.CHARSET`` character
alone, projects the pen tail with :class:`hh.synth.pen.PenModel`, resamples
each sample to ``isolated_steps`` frames and normalises the tip into the
canonical 20x20 box (``hh.schema.normalize_tip``).

``build_words_dataset`` renders words / pangrams / sensitive-format strings
and pads them to the longest sample.  Both are deterministic given
``cfg.seed``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hh.schema import CHARSET, normalize_tip
from hh.synth.pen import PenModel
from hh.synth.strokes import render_text
from hh.synth.words import PANGRAMS, WORDS, sensitive_strings


@dataclass
class SynthConfig:
    n_isolated_per_char: int = 20
    n_words: int = 300
    seed: int = 0
    sample_rate: int = 60
    isolated_steps: int = 96
    word_len_range: tuple[int, int] = (2, 8)
    tail_noise: float = 0.0008
    pen: PenModel | None = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _resample_to(tip: np.ndarray, tail: np.ndarray, mask: np.ndarray, steps: int):
    """Linear-interp tip/tail to ``steps`` frames; nearest for the mask."""
    T = len(tip)
    if T == 0:
        z = np.zeros((steps, 2), dtype=np.float32)
        return z, z.copy(), np.zeros(steps, dtype=np.uint8)
    if T == steps:
        return tip.astype(np.float32), tail.astype(np.float32), mask.astype(np.uint8)
    src = np.linspace(0.0, T - 1, T)
    # sample positions along the *source* time axis (0 .. T-1) for each of the target steps
    dst = np.linspace(0.0, T - 1, steps)
    tip_r = np.column_stack(
        [np.interp(dst, src, tip[:, 0]), np.interp(dst, src, tip[:, 1])]
    ).astype(np.float32)
    tail_r = np.column_stack(
        [np.interp(dst, src, tail[:, 0]), np.interp(dst, src, tail[:, 1])]
    ).astype(np.float32)
    idx = np.clip(np.round(dst).astype(int), 0, T - 1)
    mask_r = mask[idx].astype(np.uint8)
    return tip_r, tail_r, mask_r


def _tail_for(pen: PenModel, tip_mm: np.ndarray, rng: np.random.Generator,
              tail_noise: float) -> np.ndarray:
    tail = pen.project_tail(tip_mm / 1000.0, rng)  # mm -> m
    if tail_noise > 0.0 and len(tail):
        tail = tail + rng.normal(0.0, tail_noise, size=tail.shape)
    return tail.astype(np.float32)


def _session_pen(cfg: SynthConfig) -> PenModel:
    """One pen/camera pose shared by isolated and word datasets for a given seed."""
    if cfg.pen is not None:
        return cfg.pen
    from dataclasses import replace

    base = PenModel()
    srng = np.random.default_rng(cfg.seed + 1000)
    tilt0 = float(srng.uniform(base.tilt_deg[0], base.tilt_deg[1]))
    az0 = float(srng.uniform(0.0, 360.0))
    # pin the session pose; keep a small tilt wobble so stroke dynamics stay realistic
    return replace(base, tilt_deg=(tilt0, tilt0), azimuth_deg=az0)


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------
def build_isolated_dataset(cfg: SynthConfig | None = None) -> dict[str, np.ndarray]:
    """Per-character isolated samples.

    Returns dict with keys ``tail [N,96,2] f32``, ``tip [N,96,2] f32``
    (normalised box), ``mask [N,96] uint8``, ``label [N] int64``,
    ``length [N] int32`` (always ``isolated_steps``).
    """
    cfg = cfg if cfg is not None else SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    pen = _session_pen(cfg)
    steps = int(cfg.isolated_steps)

    tails: list[np.ndarray] = []
    tips: list[np.ndarray] = []
    tip_frames: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    labels: list[int] = []

    for idx, ch in enumerate(CHARSET):
        for _ in range(int(cfg.n_isolated_per_char)):
            tip_mm, mask, _ = render_text(ch, rng, sample_rate=cfg.sample_rate)
            tail = _tail_for(pen, tip_mm, rng, cfg.tail_noise)
            tip_frame = pen.project_tip(tip_mm / 1000.0)  # hidden tip in the tail's frame
            tf_r, tail_r, mask_r = _resample_to(tip_frame, tail, mask, steps)
            tails.append(tail_r)
            tip_frames.append(tf_r)
            tips.append(normalize_tip(tf_r))  # 20x20 box: classifier input convention
            masks.append(mask_r)
            labels.append(idx)

    N = len(labels)
    return {
        "tail": np.stack(tails).astype(np.float32).reshape(N, steps, 2),
        "tip": np.stack(tips).astype(np.float32).reshape(N, steps, 2),
        "tip_frame": np.stack(tip_frames).astype(np.float32).reshape(N, steps, 2),
        "mask": np.stack(masks).astype(np.uint8).reshape(N, steps),
        "label": np.asarray(labels, dtype=np.int64),
        "length": np.full(N, steps, dtype=np.int32),
    }


def build_words_dataset(cfg: SynthConfig | None = None) -> dict[str, np.ndarray]:
    """Word / pangram / sensitive-string samples.

    Returns dict with keys ``tail [N,Tmax,2] f32``, ``mask [N,Tmax] uint8``,
    ``char_at [N,Tmax] int16``, ``tip_frame [N,Tmax,2] f32`` (hidden tip in the
    tail's camera frame), ``text [N] str``, ``length [N] int32``.
    Padding: tail/mask/tip_frame zero, char_at -1.
    """
    cfg = cfg if cfg is not None else SynthConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    pen = _session_pen(cfg)

    n = int(cfg.n_words)
    n_sensitive = int(round(0.15 * n))
    n_pangrams = max(1, int(round(0.05 * n))) if n >= 4 else 0
    n_plain = max(0, n - n_sensitive - n_pangrams)

    lo, hi = cfg.word_len_range
    pool = [w for w in WORDS if lo <= len(w) <= hi] or list(WORDS)

    strings: list[str] = []
    strings += [pool[int(rng.integers(len(pool)))] for _ in range(n_plain)]
    strings += [PANGRAMS[int(rng.integers(len(PANGRAMS)))] for _ in range(n_pangrams)]
    strings += sensitive_strings(rng, n_sensitive)
    order = rng.permutation(len(strings))
    strings = [strings[i] for i in order]

    N = len(strings)
    records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    for s in strings:
        tip_mm, mask, cat = render_text(s, rng, sample_rate=cfg.sample_rate)
        tail = _tail_for(pen, tip_mm, rng, cfg.tail_noise)
        tip_frame = pen.project_tip(tip_mm / 1000.0)  # hidden tip in the tail's frame
        records.append((tail, mask, cat, tip_frame, len(tip_mm)))

    Tmax = max(r[4] for r in records) if records else 0
    tail = np.zeros((N, Tmax, 2), dtype=np.float32)
    mask = np.zeros((N, Tmax), dtype=np.uint8)
    char_at = np.full((N, Tmax), -1, dtype=np.int16)
    tip_frame = np.zeros((N, Tmax, 2), dtype=np.float32)
    length = np.zeros(N, dtype=np.int32)
    for i, (t, m, c, tf, L) in enumerate(records):
        tail[i, :L] = t
        mask[i, :L] = m
        char_at[i, :L] = c
        tip_frame[i, :L] = tf
        length[i] = L

    return {
        "tail": tail,
        "mask": mask,
        "char_at": char_at,
        "tip_frame": tip_frame,
        "text": np.asarray(strings, dtype="<U64"),
        "length": length,
    }


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
def save_dataset(ds: dict[str, np.ndarray], path: str) -> None:
    """Save a dataset dict to ``path`` (``.npz`` appended if missing)."""
    path = str(path)
    if not path.endswith(".npz"):
        path = path + ".npz"
    np.savez(path, **{k: np.asarray(v) for k, v in ds.items()})


def load_dataset(path: str) -> dict[str, np.ndarray]:
    """Load a dataset saved by :func:`save_dataset`."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}