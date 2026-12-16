"""Tests for hh.track.pen_tail (OpenCV pen-tail tracker).

Synthetic sequences: a light noisy grey background with a dark thick pen stub
whose tail (top end) moves diagonally; ground truth is the tail pixel
position. Also covers frames without a pen (all-NaN output) and an optional
mp4 write/read roundtrip through cv2.VideoWriter / track_pen_tail.
"""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from hh.track.pen_tail import track_frames, track_pen_tail

W, H = 320, 180


def make_pen_sequence(n=25, seed=0):
    """Light noisy background + dark pen stub, tail moving diagonally.

    Returns (frames list of gray uint8 [H,W], truth [n,2] tail pixels).
    """
    rng = np.random.default_rng(seed)
    frames, truth = [], []
    x0, y0 = 90.0, 35.0
    vx, vy = 3.6, 2.4
    for t in range(n):
        xt, yt = x0 + vx * t, y0 + vy * t
        bg = 200 + rng.integers(-8, 9, size=(H, W)).astype(np.int16)
        img = np.clip(bg, 0, 255).astype(np.uint8)
        # pen stub: thick dark line, tail = top end, body extends downward
        cv2.line(
            img,
            (int(round(xt)), int(round(yt))),
            (int(round(xt + 14)), int(round(yt + 60))),
            30,
            7,
        )
        frames.append(img)
        truth.append((xt, yt))
    return frames, np.asarray(truth)


def test_track_frames_diagonal_motion():
    frames, truth = make_pen_sequence()
    track = track_frames(frames)
    assert track.shape == (len(frames), 2)
    assert track.dtype == np.float32
    finite = np.isfinite(track).all(axis=1)
    assert finite.sum() >= len(frames) - 2  # no / few NaNs
    err = np.abs(track[finite] * W - truth[finite])  # back to pixels
    assert err.mean() < 12.0
    # the track follows the pen: moves right and down overall
    assert (track[finite][-1, 0] - track[finite][0, 0]) * W > 40.0
    assert (track[finite][-1, 1] - track[finite][0, 1]) * W > 25.0


def test_track_frames_accepts_bgr():
    frames, _ = make_pen_sequence(n=6)
    bgr = [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames]
    track = track_frames(bgr)
    assert track.shape == (6, 2)
    assert np.isfinite(track).all()


def test_track_frames_no_pen_all_nan():
    rng = np.random.default_rng(1)
    frames = [
        np.clip(200 + rng.integers(-8, 9, (H, W)), 0, 255).astype(np.uint8)
        for _ in range(10)
    ]
    track = track_frames(frames)
    assert track.shape == (10, 2)
    assert np.isnan(track).all()


def test_track_frames_empty():
    track = track_frames([])
    assert track.shape == (0, 2)


def test_track_pen_tail_video_roundtrip(tmp_path):
    frames, truth = make_pen_sequence(n=15)
    path = str(tmp_path / "pen.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    if not writer.isOpened():
        writer.release()
        pytest.skip("cv2.VideoWriter unavailable for mp4v")
    try:
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()

    track = track_pen_tail(path)
    n = min(len(track), len(truth))
    assert n > 0
    finite = np.isfinite(track[:n]).all(axis=1)
    assert finite.mean() >= 0.5
    err = np.abs(track[:n][finite] * W - truth[:n][finite])
    assert err.mean() < 20.0

    # max_frames caps the number of frames read
    track2 = track_pen_tail(path, max_frames=5)
    assert track2.shape == (min(5, n), 2)