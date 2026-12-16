"""Character segmentation of continuous pen-tail trajectories.

Splits a pen-tail position sequence ``tail`` (``[T, 2]``, camera-normalised
coordinates, nominally ~60 Hz) into per-character index ranges ``[start, end)``.

Method
------
1. Smooth the tail with a short moving average and compute per-frame speed
   (norm of the central-difference gradient).
2. Candidate pen-down runs come from ``stroke_prob`` (``> 0.5``) when given,
   otherwise from motion: frames whose speed is above a fraction of a robust
   "typical writing speed" (90th percentile), which handles pauses when no
   pen-state signal is available.
3. Consecutive runs are grouped into characters using the in-air gaps between
   them: short gaps (inter-stroke) merge, long gaps (inter-character pauses,
   or gaps in which the tail is essentially stationary) start a new character.
4. Tiny segments are absorbed into the nearer neighbour until every segment
   is at least ``min_char_frames`` long.

Ground-truth character labels are never used.
"""
from __future__ import annotations

import numpy as np

__all__ = ["segment_characters"]

_TINY = 1e-12


def _sanitize_tail(tail) -> np.ndarray:
    """Coerce to a float ``[T, 2]`` array, linearly filling non-finite samples."""
    t = np.asarray(tail, dtype=np.float64)
    if t.ndim != 2 or t.shape[1] != 2:
        raise ValueError(f"tail must be [T, 2], got shape {t.shape}")
    t = t.copy()
    for ch in (0, 1):
        col = t[:, ch]
        bad = ~np.isfinite(col)
        if bad.all():
            col[:] = 0.0
        elif bad.any():
            idx = np.arange(col.size)
            col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
    return t


def _moving_average(x: np.ndarray, width: int) -> np.ndarray:
    """Moving average along axis 0 with edge padding (no zero-pad artefacts)."""
    if width <= 1 or x.shape[0] < 3:
        return x.copy()
    if width % 2 == 0:
        width += 1
    pad = width // 2
    kernel = np.full(width, 1.0 / width)
    if x.ndim == 1:
        padded = np.pad(x, pad, mode="edge")
        return np.convolve(padded, kernel, mode="valid")
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        padded = np.pad(x[:, ch], pad, mode="edge")
        out[:, ch] = np.convolve(padded, kernel, mode="valid")
    return out


def _speed(tail: np.ndarray) -> np.ndarray:
    d = np.gradient(tail, axis=0)
    return np.hypot(d[:, 0], d[:, 1])


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Consecutive True ranges of a 1-D boolean array as ``[start, end)``."""
    idx = np.flatnonzero(np.asarray(flags, dtype=bool))
    if idx.size == 0:
        return []
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[brk + 1]))
    ends = np.concatenate((idx[brk] + 1, [idx[-1] + 1]))
    return list(zip(starts.tolist(), ends.tolist()))


def _gap_thresholds(step_rate: float) -> tuple[int, int]:
    """(long_gap, short_gap) in frames, scaled from the 60 Hz reference."""
    scale = max(float(step_rate), 1.0) / 60.0
    long_gap = max(4, int(round(5.0 * scale)))
    short_gap = max(2, int(round(3.0 * scale)))
    return long_gap, short_gap


def _group_runs(
    runs: list[tuple[int, int]],
    speed: np.ndarray,
    s_hi: float,
    long_gap: int,
    short_gap: int,
) -> list[list[tuple[int, int]]]:
    """Group consecutive pen-down runs into per-character run groups.

    A gap between two runs starts a new character when it is
    * at least ``long_gap`` frames (clear inter-character pause), or
    * longer than 1.3x the median gap and at least ``short_gap`` frames, or
    * at least ``short_gap`` frames while the tail is essentially stationary
      inside the gap (a held pen = a real pause, strong speed minimum).
    Otherwise the gap is an inter-stroke pause and the runs merge.
    """
    if len(runs) <= 1:
        return [list(r) for r in runs]
    gaps = np.array(
        [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)], dtype=np.float64
    )
    med = float(np.median(gaps))
    groups: list[list[tuple[int, int]]] = [[runs[0]]]
    for i, gap in enumerate(gaps.tolist()):
        a, b = runs[i][1], runs[i + 1][0]
        gap_speed = speed[a:b]
        stationary = gap_speed.size > 0 and float(np.median(gap_speed)) < 0.25 * s_hi
        split = (
            gap >= long_gap
            or (gap > 1.3 * med and gap >= short_gap)
            or (gap >= short_gap and stationary)
        )
        if split:
            groups.append([])
        groups[-1].append(runs[i + 1])
    return groups


def _enforce_min_length(
    segs: list[tuple[int, int]], min_char_frames: int
) -> list[tuple[int, int]]:
    """Absorb segments shorter than ``min_char_frames`` into the nearer neighbour."""
    segs = sorted(tuple(s) for s in segs)
    while len(segs) > 1:
        lengths = [b - a for a, b in segs]
        short = [i for i, ln in enumerate(lengths) if ln < min_char_frames]
        if not short:
            break
        i = min(short, key=lambda j: lengths[j])
        if i == 0:
            new = (segs[0][0], segs[1][1])
            rest = segs[2:]
        elif i == len(segs) - 1:
            new = (segs[-2][0], segs[-1][1])
            rest = segs[:-2]
        else:
            gap_left = segs[i][0] - segs[i - 1][1]
            gap_right = segs[i + 1][0] - segs[i][1]
            j = i + 1 if gap_right <= gap_left else i - 1
            new = (min(segs[i][0], segs[j][0]), max(segs[i][1], segs[j][1]))
            rest = [s for k, s in enumerate(segs) if k != i and k != j]
        segs = sorted([new] + list(rest))
    return segs


def segment_characters(
    tail: np.ndarray,
    stroke_prob: np.ndarray | None = None,
    *,
    step_rate: float = 60.0,
    min_char_frames: int = 6,
) -> list[tuple[int, int]]:
    """Split a continuous pen-tail sequence into per-character ``[start, end)`` ranges.

    Parameters
    ----------
    tail : [T, 2] array
        Pen-tail positions in camera-normalised coordinates (~60 Hz).
    stroke_prob : [T] array or None
        Per-frame probability (0..1) that the pen is on paper. When None (or
        when no frame is flagged pen-down), segmentation falls back to motion
        features: speed dips and pauses between active writing stretches.
    step_rate : float
        Sampling rate in Hz; gap thresholds scale with it.
    min_char_frames : int
        Minimum length of a character range; shorter segments are absorbed
        into the nearer neighbour.

    Returns
    -------
    list of (start, end) int tuples, sorted, non-overlapping, each covering
    one character's writing. Empty when the trajectory carries no signal.
    """
    tail = _sanitize_tail(tail)
    T = tail.shape[0]
    if T < 2:
        return []
    min_char_frames = max(1, int(min_char_frames))

    # 1) smooth + speed
    window = int(round(0.05 * step_rate))
    window = max(3, window if window % 2 == 1 else window + 1)
    smooth = _moving_average(tail, window)
    speed = _speed(smooth)

    long_gap, short_gap = _gap_thresholds(step_rate)
    s_hi = float(np.percentile(speed, 90))
    if s_hi <= _TINY:
        return []  # no motion at all -> nothing to segment

    # 2) candidate pen-down runs
    runs: list[tuple[int, int]] | None = None
    if stroke_prob is not None:
        sp = np.asarray(stroke_prob, dtype=np.float64).reshape(-1)
        if sp.shape[0] > T:
            sp = sp[:T]
        elif sp.shape[0] < T:
            sp = np.concatenate([sp, np.zeros(T - sp.shape[0])])
        runs = _runs(sp > 0.5)

    if runs is not None and len(runs) >= 2:
        groups = _group_runs(runs, speed, s_hi, long_gap, short_gap)
        segs = [(g[0][0], g[-1][1]) for g in groups]
    elif runs is not None and len(runs) == 1:
        segs = [runs[0]]
    else:
        # No usable pen-down signal (stroke_prob None, or every frame pen-up):
        # fall back to motion. Active = speed above a fraction of the typical
        # writing speed; runs of activity are the writing stretches.
        active = speed >= 0.30 * s_hi
        runs = [r for r in _runs(active) if r[1] - r[0] >= 2]
        if not runs:
            return []
        if len(runs) == 1:
            segs = [runs[0]]
        else:
            groups = _group_runs(runs, speed, s_hi, long_gap, short_gap)
            segs = [(g[0][0], g[-1][1]) for g in groups]

    segs = _enforce_min_length(segs, min_char_frames)
    return [(int(a), int(b)) for a, b in segs if b > a]