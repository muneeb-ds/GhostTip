"""OpenCV pen-tail tracker.

Detects the dark pen stub against a light background and reports its *tail*
-- the extreme contour point farthest along the pen's principal axis in the
upward (minimum-y) direction -- in camera-normalised coordinates
(``px / frame_width`` for both axes). Frames without a detection are NaN.
"""
from __future__ import annotations

import cv2
import numpy as np

__all__ = ["track_frames", "track_pen_tail"]

_TINY = 1e-12

# Darkness below the frame median tried, strong -> weak. A frame whose pixels
# are all light (no pen) yields no blob at any level and stays NaN.
_DELTA_LADDER = (40, 25, 15)
_MORPH_KERNEL = 5
_MIN_AREA_FRAC = 0.0003  # of frame area
_MIN_AREA_PX = 16
_TIP_REFINE_PX = 2.0  # average extreme contour points within this of the tip


def _to_gray(frame: np.ndarray) -> np.ndarray:
    img = np.asarray(frame)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return np.ascontiguousarray(img)


def _tail_from_contour(contour: np.ndarray) -> np.ndarray:
    """Topmost extreme of the blob along its principal axis (pixels)."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    if pts.shape[0] < 5:
        return pts[np.argmin(pts[:, 1])]
    mu = pts.mean(axis=0)
    cov = np.cov((pts - mu).T)
    if cov.ndim < 2:  # degenerate single-point blob
        return pts[0]
    evals, evecs = np.linalg.eigh(cov)
    if evals[-1] < 4.0 * max(evals[0], _TINY):
        # Blob not clearly elongated: principal axis meaningless, fall back
        # to the plain topmost pixel.
        return pts[np.argmin(pts[:, 1])]
    axis = evecs[:, -1]  # principal axis (largest eigenvalue)
    if axis[1] > 0:
        axis = -axis  # orient towards up (smaller y)
    proj = (pts - mu) @ axis
    k = int(np.argmax(proj))
    near = pts[proj >= proj[k] - _TIP_REFINE_PX]
    return near.mean(axis=0)


def _detect_tail_px(gray: np.ndarray) -> np.ndarray | None:
    """Return the pen tail in pixels for one grayscale frame, or None."""
    h, w = gray.shape[:2]
    bg_level = float(np.median(gray))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (_MORPH_KERNEL, _MORPH_KERNEL))
    min_area = max(_MIN_AREA_PX, int(_MIN_AREA_FRAC * h * w))
    for delta in _DELTA_LADDER:
        mask = (gray < bg_level - delta).astype(np.uint8) * 255
        if not mask.any():
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        best, best_area = None, 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area and area > best_area:
                best, best_area = c, area
        if best is not None:
            return _tail_from_contour(best)
    return None


def _median_smooth(track: np.ndarray) -> np.ndarray:
    """Mild (kernel-3) median filter per channel, never across NaN gaps."""
    out = track.astype(np.float32).copy()
    T, C = track.shape
    for ch in range(C):
        for i in range(T):
            if np.isnan(track[i, ch]):
                continue
            lo, hi = max(0, i - 1), min(T, i + 2)
            vals = track[lo:hi, ch]
            vals = vals[~np.isnan(vals)]
            if vals.size:
                out[i, ch] = float(np.median(vals))
    return out


def track_frames(frames: list[np.ndarray]) -> np.ndarray:
    """Track the pen tail through a sequence of frames.

    Parameters
    ----------
    frames : list of np.ndarray
        BGR or grayscale ``uint8`` frames (3-channel frames are converted).

    Returns
    -------
    [T, 2] float32 array of tail positions in camera-normalised coordinates
    (``px / width`` for x and y). Rows are ``(NaN, NaN)`` where no pen blob
    was detected. Valid stretches are lightly median-smoothed (kernel 3)
    without blurring across NaN gaps.
    """
    frames = list(frames)
    out = np.full((len(frames), 2), np.nan, dtype=np.float32)
    for i, frame in enumerate(frames):
        gray = _to_gray(frame)
        tip = _detect_tail_px(gray)
        if tip is None:
            continue
        h, w = gray.shape[:2]
        out[i, 0] = tip[0] / w
        out[i, 1] = tip[1] / w
    return _median_smooth(out)


def track_pen_tail(video: str | int, max_frames: int | None = None) -> np.ndarray:
    """Read a video (path or camera index) and return :func:`track_frames` output.

    Reads up to ``max_frames`` frames (all frames when None), then releases
    the capture. Raises ``ValueError`` if the source cannot be opened.
    """
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise ValueError(f"cannot open video source: {video!r}")
    frames: list[np.ndarray] = []
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()
    return track_frames(frames)