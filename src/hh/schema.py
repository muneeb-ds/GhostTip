"""Shared constants and coordinate conventions for the hidden-handwriting pipeline.

Every module in ``hh`` codes against the values in this file.

Coordinate conventions
----------------------
* ``tail``  - observed 2D pen-tail position in camera-normalised pixels:
  divide pixel x,y by the frame width (1280 for the reference setup), so
  x is roughly [0, 1] and y roughly [0, frame_h / frame_w].
* ``tip``   - the hidden writing-plane position.  For learning targets it is
  normalised per character into a ``20 x 20`` box centred at ``(20, 20)``
  (i.e. coordinates live in ``[10, 30]``), matching HW-Spy (CCS'25).
* ``mask``  - per-frame stroke mask: 1 = pen on paper (writing), 0 = pen in air.
"""
from __future__ import annotations

import numpy as np

# 72 classes, same inventory as HW-Spy: A-Z, a-z, 0-9 and 10 symbols.
CHARSET: list[str] = list(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "0123456789"
    "-.?!*@#$%&"
)
NUM_CLASSES: int = len(CHARSET)
CHAR_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CHARSET)}

# Reference capture geometry (HW-Spy online-attack setup).
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FPS = 30

# Reconstruction target box: half-extent 10 around (20, 20).
BOX_CENTER = 20.0
BOX_HALF = 10.0

# Synthetic temporal resolution (samples per second) used by hh.synth.
SAMPLE_RATE = 60

# Placement of the projected camera frame (must match hh.synth.pen.PenModel.frame_center).
# The reconstructor is trained on coordinates shifted by -FRAME_CENTER so its outputs
# are zero-mean (radically easier to optimise than predicting the ~0.5 bias while the
# writing signal itself is only ~0.03 wide).
FRAME_CENTER = np.array([0.5, 0.22], dtype=np.float32)
FRAME_CENTER_T = (0.5, 0.22)
# Scale unit (frame widths) the trajectory reconstructor is trained in: a whole character in
# the camera frame is only ~0.003-0.01 frame widths wide, so the network works on
# (coord - FRAME_CENTER) / RECON_UNIT, which puts inputs/targets at O(0.1-1).
RECON_UNIT = 0.01


def normalize_tip(xy: np.ndarray, center: float = BOX_CENTER, half: float = BOX_HALF) -> np.ndarray:
    """Normalise a ``[T, 2]`` tip trajectory into the canonical character box.

    Uniform (aspect-preserving) scale so the larger bounding-box side spans
    ``2 * half``, then translate the bounding-box centre to ``(center, center)``.
    Handles degenerate (single point) trajectories without dividing by zero.
    """
    xy = np.asarray(xy, dtype=np.float32)
    out = np.zeros_like(xy)
    if len(xy) == 0:
        return out
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = float(max(hi[0] - lo[0], hi[1] - lo[1]))
    scale = (2.0 * half) / span if span > 1e-6 else 1.0
    mid = (lo + hi) / 2.0
    out = (xy - mid) * scale + center
    return out.astype(np.float32)
