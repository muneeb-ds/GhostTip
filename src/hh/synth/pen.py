"""Physical pen + camera model mapping hidden tip positions to observed tail.

The pen is a rigid rod of length ``pen_length`` attached at the tip and
pointing along ``u = (sin(tilt)cos(az), sin(tilt)sin(az), cos(tilt))`` with z
up from the table plane.  Tilt is drawn once per session; azimuth drifts
slowly (``azimuth_jitter_deg``) with a small tremor component.  The tail is
``tip + L*u`` plus ``tail_jitter_m`` noise, projected through a pinhole
camera (height ``camera_height_m``, downward pitch ``camera_pitch_deg``,
focal ``camera_focal_px``), then aspect-preserving affine-fitted into the
upper part of the 1280x720 reference frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Reference frame the normalised output lives in.
_REF_WIDTH = 1280

# Target box for the affine fit, in camera-normalised units (px / frame width;
# note y is px_y / width, so the y range is expressed in width units).
_BOX_X = (0.06, 0.94)
_BOX_Y = (0.03, 0.52)


def _smooth_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Zero-mean, unit-std temporally smooth noise of length ``n``."""
    if n <= 0:
        return np.zeros(0)
    if n < 4:
        return rng.normal(0.0, 1.0, n)
    w = rng.normal(0.0, 1.0, n)
    # slow drift: kernel spans a good fraction of the (<= 60 Hz) sample window so pen
    # orientation changes on ~0.3 s timescales rather than frame to frame
    k = max(2, min(24, n // 2))
    kern = np.ones(k) / k
    for _ in range(2):
        w = np.convolve(w, kern, mode="same")
    std = float(w.std())
    if std > 1e-9:
        w = w / std
    return w


@dataclass
class PenModel:
    pen_length: float = 0.14
    tilt_deg: tuple[float, float] = (15.0, 35.0)
    azimuth_jitter_deg: float = 0.05
    tail_jitter_m: float = 0.0002
    camera_focal_px: float = 1100.0
    camera_height_m: float = 0.60
    camera_pitch_deg: float = 25.0
    # If set, use this azimuth (degrees) instead of drawing a fresh random one on every
    # project_tail call.  Dataset builders pin one session pose so the tail->tip mapping
    # is identifiable across samples.
    azimuth_deg: float | None = None
    # Fixed zoom + placement of the projected image in frame-width-normalised units.
    # Absolute (NOT per-sample normalised): this keeps the tail<->tip relation a single
    # fixed (affine-ish) map across samples, which is what makes reconstruction learnable.
    frame_zoom: float = 1.0
    frame_center: tuple[float, float] = (0.5, 0.22)

    def _project(self, pts_m: np.ndarray) -> np.ndarray:
        """Pinhole-project world points ``[T, 3]`` (metres) to absolute frame coords."""
        theta = np.deg2rad(self.camera_pitch_deg)
        H = self.camera_height_m
        C = np.array([0.0, -H * np.tan(theta), H])          # fixed camera aimed at origin
        d = np.array([0.0, np.sin(theta), -np.cos(theta)])  # optical axis
        r = np.array([1.0, 0.0, 0.0])                        # image right
        up = np.array([0.0, np.cos(theta), np.sin(theta)])   # image up
        v = pts_m - C
        xc = v @ r
        yc = v @ up
        zc = np.maximum(v @ d, 0.05)
        f = self.camera_focal_px
        px = f * xc / zc
        py = -f * yc / zc
        out = np.column_stack(
            [self.frame_center[0] + self.frame_zoom * px / _REF_WIDTH,
             self.frame_center[1] + self.frame_zoom * py / _REF_WIDTH]
        )
        return out.astype(np.float32)

    def project_tip(self, tip_m: np.ndarray) -> np.ndarray:
        """Where the hidden pen tip (table plane, z=0) sits in the same frame as the tail."""
        tip = np.asarray(tip_m, dtype=np.float64).reshape(-1, 2)
        pts = np.column_stack([tip, np.zeros(len(tip))])
        return self._project(pts)

    def project_tail(self, tip_m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Map a tip trajectory to absolute camera-normalised pen-tail positions.

        ``tip_m``: ``[T, 2]`` tip positions in metres on the table plane (z = 0).
        Tilt/azimuth wobble + tremor + ``tail_jitter_m`` noise are applied per call.
        Returns ``[T, 2]`` float32 coordinates in the same absolute frame as
        :meth:`project_tip` (``hh.schema`` tail convention: px / frame_width * zoom).
        """
        tip = np.asarray(tip_m, dtype=np.float64)
        if tip.ndim == 1:
            tip = tip[None, :]
        T = len(tip)
        if T == 0:
            return np.zeros((0, 2), dtype=np.float32)

        # ---- pen orientation (drawn per session, varying slowly) ---------
        tilt0 = float(rng.uniform(self.tilt_deg[0], self.tilt_deg[1]))
        if self.azimuth_deg is None:
            az0 = float(rng.uniform(0.0, 360.0))
        else:
            az0 = float(self.azimuth_deg)
        tilt_amp = 0.05 * max(0.0, self.tilt_deg[1] - self.tilt_deg[0])
        tilt = np.full(T, tilt0) + tilt_amp * _smooth_noise(T, rng)       # deg
        az = np.full(T, az0) + self.azimuth_jitter_deg * _smooth_noise(T, rng)
        az += 0.05 * self.azimuth_jitter_deg * rng.normal(0.0, 1.0, T)
        tilt_r = np.deg2rad(tilt)
        az_r = np.deg2rad(az)
        u = np.column_stack(
            [np.sin(tilt_r) * np.cos(az_r),
             np.sin(tilt_r) * np.sin(az_r),
             np.cos(tilt_r)]
        )  # [T, 3]

        # ---- tail in world coordinates ------------------------------------
        tail_w = np.column_stack([tip, np.zeros(T)]) + self.pen_length * u
        tail_w += rng.normal(0.0, self.tail_jitter_m, tail_w.shape)
        return self._project(tail_w)
