"""Synthetic video rendering of the pen stub from a tail track.

Each frame shows a light, slightly noisy desk background with a dark pen
stub: the tracked tail point plus the pen body extending down-right toward
an (optional) beige "hand" blob that leaves the bottom of the frame.
Tail coordinates are camera-normalised: pixel position = ``tail * width``.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

# Pen stub geometry (pixels).
_PEN_DIR = np.array([0.25, 1.0])          # image coords (y down): down-right
_PEN_DIR = _PEN_DIR / np.linalg.norm(_PEN_DIR)
_PEN_LEN = 220.0
_PEN_WIDTH = 14
_HAND_OFFSET = 90.0
_HAND_RADIUS = 120

_PEN_BGR = (45, 38, 32)
_HIGHLIGHT_BGR = (110, 102, 94)
_HAND_BGR = (168, 196, 214)


def _desk_background(width: int, height: int, seed: int) -> np.ndarray:
    """Light desk: base colour + vertical gradient + fixed gaussian noise."""
    rng = np.random.default_rng(seed)
    yy = np.linspace(0.0, 1.0, height)[:, None, None]
    base = np.array([196.0, 208.0, 222.0])  # BGR, light warm desk
    img = base[None, None, :] * (1.0 - 0.15 * yy)
    img = img + rng.normal(0.0, 4.0, (height, width, 3))
    return np.clip(img, 0, 255).astype(np.uint8)


def _render_frames(tail: np.ndarray, width: int, height: int, seed: int) -> list[np.ndarray]:
    tail = np.asarray(tail, dtype=np.float32)
    if tail.ndim == 1:
        tail = tail[None, :]
    if len(tail) == 0:
        return []
    bg = _desk_background(width, height, seed)
    perp = np.array([-_PEN_DIR[1], _PEN_DIR[0]])
    frames: list[np.ndarray] = []
    for i in range(len(tail)):
        f = bg.copy()
        p = np.array([float(tail[i, 0]) * width, float(tail[i, 1]) * width])
        # The tracked point is the *extreme* point of the dark pen blob, so start the pen
        # body one cap radius past p: the rounded cap then ends exactly at p.
        start = p + _PEN_DIR * (_PEN_WIDTH / 2.0)
        end = p + _PEN_DIR * _PEN_LEN
        hand_c = end + _PEN_DIR * _HAND_OFFSET

        # beige hand blob behind the pen
        cv2.circle(
            f, (int(round(hand_c[0])), int(round(hand_c[1]))),
            _HAND_RADIUS, _HAND_BGR, -1, lineType=cv2.LINE_AA,
        )
        # pen body (rounded ends) + highlight
        cv2.line(
            f, (int(round(start[0])), int(round(start[1]))),
            (int(round(end[0])), int(round(end[1]))),
            _PEN_BGR, _PEN_WIDTH, lineType=cv2.LINE_AA,
        )
        cv2.circle(f, (int(round(start[0])), int(round(start[1]))),
                   _PEN_WIDTH // 2, _PEN_BGR, -1, lineType=cv2.LINE_AA)
        cv2.circle(f, (int(round(end[0])), int(round(end[1]))),
                   _PEN_WIDTH // 2, _PEN_BGR, -1, lineType=cv2.LINE_AA)
        h0 = start + perp * 4.0
        h1 = end + perp * 4.0
        cv2.line(
            f, (int(round(h0[0])), int(round(h0[1]))),
            (int(round(h1[0])), int(round(h1[1]))),
            _HIGHLIGHT_BGR, 3, lineType=cv2.LINE_AA,
        )
        frames.append(f)
    return frames


def render_pen_frames(
    tail: np.ndarray,
    out_dir: str,
    *,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    seed: int = 0,
) -> list[str]:
    """Render BGR PNG frames ``frame_00000.png ...`` into ``out_dir``.

    ``tail`` is ``[T, 2]`` camera-normalised; pixel position of the tail
    point is ``(tail[:,0] * width, tail[:,1] * width)``.  Returns the list
    of written file paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    frames = _render_frames(tail, width, height, seed)
    paths: list[str] = []
    for i, f in enumerate(frames):
        p = os.path.join(out_dir, f"frame_{i:05d}.png")
        cv2.imwrite(p, f)
        paths.append(p)
    return paths


def render_pen_video(tail: np.ndarray, out_path: str, **kw) -> str:
    """Render the same frames to an mp4 (cv2.VideoWriter, mp4v).

    If the writer cannot be opened, falls back to writing the PNG frames
    into ``out_path + "_frames"`` and returns that directory instead.
    """
    width = int(kw.get("width", 1280))
    height = int(kw.get("height", 720))
    fps = float(kw.get("fps", 30))
    seed = int(kw.get("seed", 0))

    frames = _render_frames(tail, width, height, seed)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    if vw.isOpened():
        for f in frames:
            vw.write(f)
        vw.release()
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return out_path
    else:
        vw.release()

    # Fallback: write the frames as PNGs.
    d = out_path + "_frames"
    os.makedirs(d, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(d, f"frame_{i:05d}.png"), f)
    return d