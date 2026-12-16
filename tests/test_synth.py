"""Tests for the hh.synth module (words, strokes, pen, dataset, video)."""
from __future__ import annotations

import os

import cv2
import numpy as np
import pytest

from hh.schema import CHARSET, CHAR_TO_IDX
from hh.synth.dataset import (
    SynthConfig,
    build_isolated_dataset,
    build_words_dataset,
    load_dataset,
    save_dataset,
)
from hh.synth.pen import PenModel
from hh.synth.strokes import glyph_strokes, render_text
from hh.synth.video import render_pen_frames, render_pen_video
from hh.synth.words import PANGRAMS, WORDS, sensitive_strings


# ---------------------------------------------------------------------------
# words
# ---------------------------------------------------------------------------
def test_words_inventory():
    assert len(WORDS) >= 200
    assert all(2 <= len(w) <= 10 and w.islower() and w.isalpha() for w in WORDS)
    assert len(PANGRAMS) >= 3
    rng = np.random.default_rng(0)
    ss = sensitive_strings(rng, 30)
    assert len(ss) == 30
    assert all(9 <= len(s) <= 14 for s in ss)


# ---------------------------------------------------------------------------
# strokes
# ---------------------------------------------------------------------------
def test_glyph_strokes_all_chars():
    for c in CHARSET:
        strokes = glyph_strokes(c)
        assert len(strokes) >= 1, f"no strokes for {c!r}"
        for st in strokes:
            assert st.ndim == 2 and st.shape[1] == 2
            assert len(st) >= 2
            assert np.isfinite(st).all()


def test_glyph_strokes_deterministic_and_cached():
    a = glyph_strokes("g")
    b = glyph_strokes("g")
    assert a is b  # cached
    assert np.array_equal(a[0], b[0])


def test_render_text_hello():
    rng = np.random.default_rng(0)
    tip, mask, cat = render_text("Hello", rng)
    T = len(tip)
    assert T > 0
    assert tip.shape == (T, 2) and tip.dtype == np.float32
    assert mask.shape == (T,) and mask.dtype == np.uint8
    assert cat.shape == (T,) and cat.dtype == np.int16
    assert np.isfinite(tip).all()
    # tip in a sane mm range (cap height ~6 mm)
    assert tip[:, 1].min() > -5.0 and tip[:, 1].max() < 12.0
    # mask is 0/1 and has pen-down frames
    assert set(np.unique(mask)) <= {0, 1}
    assert mask.sum() > 0
    # char_at: every char of "Hello" present, in order, with -1 gaps
    seen = [c for c in cat if c >= 0]
    assert sorted(set(seen)) == sorted({CHAR_TO_IDX[c] for c in "Hello"})
    firsts = [next(i for i, c in enumerate(cat) if c == CHAR_TO_IDX[ch]) for ch in "Hello"]
    assert firsts == sorted(firsts)
    assert (-1 in cat)  # inter-character gaps exist
    # every character has at least one pen-down frame
    for ch in "Hello":
        m = cat == CHAR_TO_IDX[ch]
        assert (mask[m] == 1).sum() >= 3


def test_render_text_char_at_consistency():
    rng = np.random.default_rng(1)
    text = "ab3?"
    tip, mask, cat = render_text(text, rng)
    assert len(tip) == len(mask) == len(cat)
    # -1 only appears in runs (gaps), and runs of -1 exist between chars
    idx_runs = []
    cur = None
    for c in cat:
        if c != cur:
            idx_runs.append(c)
            cur = c
    expected = [CHAR_TO_IDX[ch] for ch in text]
    # each char's index appears as a contiguous block
    for e in expected:
        assert e in idx_runs
    # gaps between chars are -1: two different char indices never touch
    for a, b in zip(idx_runs, idx_runs[1:]):
        if a >= 0 and b >= 0:
            assert a == b


def test_render_text_empty():
    rng = np.random.default_rng(2)
    tip, mask, cat = render_text("", rng)
    assert tip.shape == (0, 2) and mask.shape == (0,) and cat.shape == (0,)


# ---------------------------------------------------------------------------
# pen
# ---------------------------------------------------------------------------
def test_project_tail_bounds():
    rng = np.random.default_rng(3)
    T = 300
    traj = np.cumsum(rng.normal(0.0, 0.3, (T, 2)), axis=0) + 20.0
    tail = PenModel().project_tail(traj / 1000.0, rng)
    assert tail.shape == (T, 2)
    assert tail.dtype == np.float32
    assert np.isfinite(tail).all()
    # absolute camera-frame coordinates (no per-sample re-fitting): a few-mm trajectory
    # spans a modest fraction of the frame; the constant pen parallax offset is allowed
    # to push coordinates outside [0, 1].
    assert tail.max(axis=0)[0] - tail.min(axis=0)[0] < 1.0
    assert tail.max(axis=0)[1] - tail.min(axis=0)[1] < 1.0
    assert np.abs(tail).max() < 10.0


def test_project_tail_degenerate():
    rng = np.random.default_rng(4)
    # freeze orientation and jitter -> constant tip gives a constant tail
    pen = PenModel(tail_jitter_m=0.0, azimuth_jitter_deg=0.0, tilt_deg=(20.0, 20.0))
    tail = pen.project_tail(np.full((50, 2), 12.0), rng)
    assert tail.shape == (50, 2)
    assert np.isfinite(tail).all()
    # constant tip -> constant tail (fixed parallax offset), no per-sample re-fitting
    assert np.allclose(tail, tail[0:1], atol=1e-6)


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
def test_build_isolated_dataset():
    cfg = SynthConfig(n_isolated_per_char=1, n_words=2)
    ds = build_isolated_dataset(cfg)
    N = len(CHARSET)
    assert set(ds) == {"tail", "tip", "tip_frame", "mask", "label", "length"}
    assert ds["tail"].shape == (N, 96, 2) and ds["tail"].dtype == np.float32
    assert ds["tip"].shape == (N, 96, 2) and ds["tip"].dtype == np.float32
    assert ds["tip_frame"].shape == (N, 96, 2) and ds["tip_frame"].dtype == np.float32
    assert ds["mask"].shape == (N, 96) and ds["mask"].dtype == np.uint8
    assert ds["label"].shape == (N,) and ds["label"].dtype == np.int64
    assert ds["length"].shape == (N,) and ds["length"].dtype == np.int32
    assert (ds["length"] == 96).all()
    assert (ds["label"] == np.arange(N)).all()
    # normalize_tip centres every sample at (20, 20) inside [10, 30]
    tip = ds["tip"]
    assert tip.min() >= 9.9 and tip.max() <= 30.1
    ctr = (tip.min(axis=1) + tip.max(axis=1)) / 2.0
    assert np.abs(ctr - 20.0).max() < 0.05
    # determinism
    ds2 = build_isolated_dataset(cfg)
    assert np.array_equal(ds["tail"], ds2["tail"])
    assert np.array_equal(ds["tip"], ds2["tip"])


def test_build_words_dataset():
    cfg = SynthConfig(n_isolated_per_char=1, n_words=10)
    ds = build_words_dataset(cfg)
    assert set(ds) == {"tail", "mask", "char_at", "tip_frame", "text", "length"}
    N, Tmax = ds["tail"].shape[0], ds["tail"].shape[1]
    assert N == 10
    assert ds["tail"].shape == (N, Tmax, 2) and ds["tail"].dtype == np.float32
    assert ds["mask"].shape == (N, Tmax) and ds["mask"].dtype == np.uint8
    assert ds["char_at"].shape == (N, Tmax) and ds["char_at"].dtype == np.int16
    assert ds["text"].shape == (N,)
    assert ds["length"].shape == (N,) and ds["length"].dtype == np.int32
    assert (ds["length"] <= Tmax).all() and (ds["length"] > 0).all()
    for i in range(N):
        s = str(ds["text"][i])
        assert len(s) > 0
        L = int(ds["length"][i])
        # padding is zeros / -1
        assert (ds["mask"][i, L:] == 0).all()
        assert (ds["char_at"][i, L:] == -1).all()
        assert np.allclose(ds["tail"][i, L:], 0.0)
        # written region has real content
        assert ds["mask"][i, :L].sum() > 0
        assert (ds["char_at"][i, :L] >= 0).any()


def test_save_load_roundtrip(tmp_path):
    cfg = SynthConfig(n_isolated_per_char=1, n_words=5)
    ds = build_words_dataset(cfg)
    p = tmp_path / "ds"
    save_dataset(ds, str(p))
    assert os.path.exists(str(p) + ".npz")
    ds2 = load_dataset(str(p) + ".npz")
    assert set(ds2) == set(ds)
    for k in ds:
        assert np.array_equal(ds[k], ds2[k]), k
    # text strings survive
    assert [str(s) for s in ds2["text"]] == [str(s) for s in ds["text"]]


# ---------------------------------------------------------------------------
# video
# ---------------------------------------------------------------------------
def test_render_pen_frames(tmp_path):
    tail = np.array(
        [[0.50, 0.20], [0.52, 0.21], [0.55, 0.23], [0.58, 0.26]],
        dtype=np.float32,
    )
    out = tmp_path / "frames"
    paths = render_pen_frames(tail, str(out), width=320, height=180)
    assert len(paths) == 4
    for p in paths:
        assert os.path.exists(p) and os.path.getsize(p) > 0
    img = cv2.imread(paths[0])
    assert img is not None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # the dark pen stub is visible
    assert (gray < 100).sum() > 0
    # blob moves between frames
    d0 = (cv2.cvtColor(cv2.imread(paths[0]), cv2.COLOR_BGR2GRAY) < 100)
    d1 = (cv2.cvtColor(cv2.imread(paths[-1]), cv2.COLOR_BGR2GRAY) < 100)
    assert not np.array_equal(d0, d1)


def test_render_pen_video(tmp_path):
    rng = np.random.default_rng(0)
    tail = np.cumsum(rng.normal(0.0, 0.005, (30, 2)), axis=0) + np.array([0.5, 0.25])
    out = str(tmp_path / "pen.mp4")
    res = render_pen_video(tail, out, width=320, height=180, fps=15)
    assert os.path.exists(res)
    if res.endswith(".mp4"):
        assert os.path.getsize(res) > 0
    else:  # fallback dir
        assert os.listdir(res)