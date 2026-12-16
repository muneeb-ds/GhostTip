"""Glyph strokes and writing simulation.

``glyph_strokes(char)`` turns one character into a list of pen strokes built
from matplotlib ``TextPath`` polygons (DejaVu Sans).  Coordinates are unitless
with y up, baseline at y=0 and cap height ~1; ``render_text`` maps that unit
box to real millimetres (cap height ~6 mm).

``render_text(text, rng, sample_rate=...)`` simulates writing ``text`` on
paper: per-character affine jitter, per-stroke speed with ease-in/out,
pen-up transitions between strokes (1-2 frames) and between characters
(6-10 frames), and small tremor.  Returns ``(tip_mm [T,2], mask [T],
char_at [T])``.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from hh.schema import CHAR_TO_IDX

# Real-world scale used by render_text: cap height ~6 mm.
CAP_HEIGHT_MM = 6.0

_FONT = FontProperties(family="DejaVu Sans")

# Cap height of DejaVu Sans at size=1 (cached).
_CAP_HEIGHT: float | None = None


def _cap_height() -> float:
    global _CAP_HEIGHT
    if _CAP_HEIGHT is None:
        tp = TextPath((0, 0), "H", size=1.0, prop=_FONT)
        _CAP_HEIGHT = float(tp.get_extents().height)
        if _CAP_HEIGHT <= 1e-9:  # pragma: no cover
            _CAP_HEIGHT = 0.7
    return _CAP_HEIGHT


# ---------------------------------------------------------------------------
# Parametric fallbacks (used only if TextPath fails for a character).
# ---------------------------------------------------------------------------
def _circle(cx: float, cy: float, r: float, n: int = 13) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n)
    return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])


def _fallback_strokes(char: str) -> list[np.ndarray]:
    """Simple parametric strokes for characters TextPath cannot handle."""
    if char == ".":
        return [_circle(0.15, 0.07, 0.06)]
    if char == "-":
        return [np.array([[0.0, 0.35], [0.2, 0.35], [0.4, 0.35], [0.6, 0.35]])]
    if char == "?":
        t = np.linspace(-0.5 * np.pi, np.pi, 14)
        arc = np.column_stack([0.35 + 0.25 * np.cos(t), 0.72 + 0.22 * np.sin(t)])
        stem = np.array([[0.35, 0.5], [0.35, 0.4], [0.35, 0.3], [0.35, 0.22]])
        return [np.vstack([arc, stem]), _circle(0.35, 0.06, 0.05, n=9)]
    if char == "!":
        stem = np.array([[0.15, 0.95], [0.15, 0.7], [0.15, 0.45], [0.15, 0.25]])
        return [stem, _circle(0.15, 0.06, 0.05, n=9)]
    # Generic fallback: a small loop.
    return [_circle(0.35, 0.5, 0.3, n=17)]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _dedupe(pts: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Drop consecutive (near-)equal points."""
    if len(pts) < 2:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    keep[1:] = d > eps
    # Also drop a repeated closing point.
    if len(pts) > 1 and np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < eps:
        keep[-1] = False
    return pts[keep]


def _resample(pts: np.ndarray, spacing: float = 0.02, kmin: int = 6, kmax: int = 160) -> np.ndarray:
    """Resample a polyline by arc length to a reasonable number of points."""
    if len(pts) < 2:
        return pts
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cs = np.concatenate([[0.0], np.cumsum(d)])
    total = float(cs[-1])
    if total <= 1e-9:
        return pts[:2]
    k = int(np.clip(round(total / spacing) + 1, kmin, kmax))
    s = np.linspace(0.0, total, k)
    return np.column_stack(
        [np.interp(s, cs, pts[:, 0]), np.interp(s, cs, pts[:, 1])]
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def glyph_strokes(char: str) -> list[np.ndarray]:
    """Pen strokes for one character: list of ``[K_i, 2]`` float arrays.

    y up, baseline y=0, cap height ~1.  Built from matplotlib ``TextPath``
    (DejaVu Sans) polygons; each contour becomes one stroke.  Tiny contours
    (< 4 points after dedupe) are dropped.  Results are cached -- do not
    mutate the returned arrays.
    """
    try:
        tp = TextPath((0, 0), char, size=1.0, prop=_FONT)
        raw = tp.to_polygons()
    except Exception:
        return _fallback_strokes(char)

    scale = 1.0 / _cap_height()
    strokes: list[np.ndarray] = []
    for poly in raw:
        p = np.asarray(poly, dtype=np.float64) * scale
        if p.ndim != 2 or len(p) < 2:
            continue
        p = _dedupe(p)
        if len(p) < 4:  # tiny contour -> drop
            continue
        strokes.append(_resample(p))
    if not strokes:
        return _fallback_strokes(char)
    return strokes


def _smoothstep(t: np.ndarray) -> np.ndarray:
    """Ease-in/out velocity profile (zero derivative at both ends)."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _point_along(stroke: np.ndarray, prog: np.ndarray) -> np.ndarray:
    """Arc-length interpolation along a stroke; ``prog`` in [0, 1] -> [T,2]."""
    d = np.hypot(np.diff(stroke[:, 0]), np.diff(stroke[:, 1]))
    cs = np.concatenate([[0.0], np.cumsum(d)])
    total = float(cs[-1])
    if total <= 1e-12:
        return np.tile(stroke[0], (len(prog), 1))
    s = prog * total
    return np.column_stack([np.interp(s, cs, stroke[:, 0]), np.interp(s, cs, stroke[:, 1])])


def render_text(
    text: str,
    rng: np.random.Generator,
    *,
    sample_rate: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate writing ``text`` on paper.

    Returns ``(tip_xy, mask, char_at)``:

    * ``tip_xy`` -- ``[T, 2]`` float32 pen-tip positions in millimetres
      (y up, baseline ~0; cap height ~``CAP_HEIGHT_MM``).
    * ``mask`` -- ``[T]`` uint8, 1 = pen on paper, 0 = pen in air.
    * ``char_at`` -- ``[T]`` int16, index into ``hh.schema.CHARSET`` of the
      character being written (constant during that character's frames,
      including its intra-character pen-up transitions), -1 during the
      in-air gaps between characters (and for characters outside CHARSET).
    """
    tips: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    cats: list[np.ndarray] = []

    cursor_x = 0.0          # mm, left edge of the current character
    baseline_y = 0.0        # mm, drifting baseline
    prev_end: np.ndarray | None = None   # last tip position (mm)

    for ch in text:
        idx = CHAR_TO_IDX.get(ch)
        strokes = glyph_strokes(ch) if idx is not None else []
        if not strokes:
            # Space / unknown glyph: pen stays up, just a longer pause.
            n_gap = int(rng.integers(6, 11))
            if prev_end is not None:
                tips.append(np.tile(prev_end, (n_gap, 1)))
            else:
                tips.append(np.zeros((n_gap, 2)))
            masks.append(np.zeros(n_gap, dtype=np.uint8))
            cats.append(np.full(n_gap, -1, dtype=np.int16))
            cursor_x += 3.0  # mm advance for the blank
            continue

        # ---- per-character affine jitter ---------------------------------
        s = float(rng.uniform(0.8, 1.2))            # scale
        shear = float(rng.uniform(-0.15, 0.15))     # slant
        rot = float(np.deg2rad(rng.uniform(-4.0, 4.0)))
        baseline_y += float(rng.normal(0.0, 0.12))  # baseline drift (mm)

        cos_r, sin_r = np.cos(rot), np.sin(rot)
        x_max = 0.0
        t_strokes: list[np.ndarray] = []
        for st in strokes:
            p = st.astype(np.float64).copy()
            p[:, 0] += shear * p[:, 1]              # slant
            xr = cos_r * p[:, 0] - sin_r * p[:, 1]  # rotate
            yr = sin_r * p[:, 0] + cos_r * p[:, 1]
            # glyph units are cap-height ~1; convert to millimetres on the page
            p = np.column_stack([xr, yr]) * (s * CAP_HEIGHT_MM)
            p[:, 0] += cursor_x                     # place
            p[:, 1] += baseline_y
            t_strokes.append(p)
            x_max = max(x_max, float(p[:, 0].max()) - cursor_x)

        # ---- timeline -----------------------------------------------------
        for si, st in enumerate(t_strokes):
            if prev_end is None:
                start = st[0]
            else:
                if si == 0:
                    # Inter-character pen-up gap: clearly longer (6-10 frames).
                    n_gap = int(rng.integers(6, 11))
                    cat_fill = -1
                else:
                    # Intra-character stroke transition: 1-2 frames.
                    n_gap = int(rng.integers(1, 3))
                    cat_fill = idx if idx is not None else -1
                a = np.tile(prev_end, (n_gap, 1))
                b = np.tile(st[0], (n_gap, 1))
                w = np.linspace(0.0, 1.0, n_gap + 2)[1:-1, None]
                tips.append(a * (1.0 - w) + b * w)
                masks.append(np.zeros(n_gap, dtype=np.uint8))
                cats.append(np.full(n_gap, cat_fill, dtype=np.int16))

            # Pen-down: ease-in/out along the stroke, ~0.12-0.28 s (human handwriting pace).
            dur = float(rng.uniform(0.12, 0.28))
            n = max(3, int(round(dur * sample_rate)))
            tau = np.linspace(0.0, 1.0, n)
            prog = _smoothstep(tau)
            pts = _point_along(st, prog)
            tips.append(pts)
            masks.append(np.ones(n, dtype=np.uint8))
            cats.append(np.full(n, idx if idx is not None else -1, dtype=np.int16))
            prev_end = pts[-1].copy()

        cursor_x += x_max + float(rng.uniform(0.8, 1.6))  # advance + gap (mm)

    if not tips:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
            np.zeros((0,), dtype=np.int16),
        )

    tip = np.vstack(tips).astype(np.float32)
    mask = np.concatenate(masks).astype(np.uint8)
    cat = np.concatenate(cats).astype(np.int16)

    # ---- tremor: small correlated noise while the pen is on paper --------
    if mask.any():
        w = rng.normal(0.0, 1.0, size=len(tip))
        # smooth twice -> temporally correlated tremor
        for _ in range(2):
            k = np.array([0.25, 0.5, 0.25])
            w = np.convolve(w, k, mode="same")
        amp = 0.035  # mm
        tip[mask == 1] += (w[mask == 1] * amp)[:, None].astype(np.float32)

    return tip, mask, cat