"""Tests for hh.decode.segment (character segmentation) and hh.decode.lm.

Segmentation is tested on hand-built synthetic word trajectories: each
character is two 10-frame sine-like strokes with a short pen-up gap between
strokes (inter-stroke) and a longer pen-up gap between characters
(inter-character), plus small positional noise. Ground truth is the frame
range each character was written in; segments must match within +-3 frames.

SpellCorrector tests use a tmp wordlist file so they are independent of the
system dictionary content; the default-constructor test only asserts
membership properties that hold for both the system dict and the embedded
fallback.
"""
from __future__ import annotations

import numpy as np
import pytest

from hh.decode.lm import SpellCorrector
from hh.decode.segment import segment_characters

WIDTH = 320.0  # synthetic frame width used to normalise tails


# --------------------------------------------------------------------------
# synthetic word trajectories
# --------------------------------------------------------------------------

def make_word_trajectory(
    n_chars,
    *,
    seed=0,
    intra_gap=2,
    inter_gap=7,
    stroke_frames=10,
    noise_px=0.25,
):
    """Build a synthetic ``n_chars``-character word trajectory.

    Each character: two ``stroke_frames``-long strokes (sine-like horizontal
    travel), separated by ``intra_gap`` held-still frames; characters are
    separated by ``inter_gap`` held-still frames. Returns
    ``(tail [T,2] normalised by WIDTH, stroke_prob [T], truth [(start,end)])``
    where truth[k] is the frame range character k was written in.
    """
    rng = np.random.default_rng(seed)
    xs, ys, probs = [], [], []
    truth = []
    x, y = 60.0, 60.0
    dx, dy = 45.0, 10.0
    for _c in range(n_chars):
        char_start = len(xs)
        t = np.linspace(0.0, 1.0, stroke_frames)
        sx = x + dx * t
        sy = y + 3.0 * np.sin(2.0 * np.pi * (t + 0.1 * _c))
        xs.extend(sx)
        ys.extend(sy)
        probs.extend([0.95] * stroke_frames)
        for _ in range(intra_gap):  # inter-stroke pen-up (held still)
            xs.append(sx[-1])
            ys.append(sy[-1])
            probs.append(0.05)
        ex, ey = sx[-1], sy[-1]
        sx2 = np.linspace(ex, x, stroke_frames)  # second stroke back to start
        sy2 = np.linspace(ey, y + dy, stroke_frames)
        xs.extend(sx2)
        ys.extend(sy2)
        probs.extend([0.95] * stroke_frames)
        truth.append((char_start, len(xs)))
        if _c < n_chars - 1:  # inter-character pen-up pause
            for _ in range(inter_gap):
                xs.append(xs[-1])
                ys.append(ys[-1])
                probs.append(0.05)
        y += dy
    pts = np.stack([xs, ys], axis=1)
    pts = pts + rng.normal(0.0, noise_px, pts.shape)
    return pts / WIDTH, np.asarray(probs), truth


def _check_segments(segs, T, truth=None, min_len=8):
    """Sorted, non-overlapping, in-range, min-length; bounds vs truth."""
    assert isinstance(segs, list)
    prev_end = -1
    for a, b in segs:
        assert isinstance(a, int) and isinstance(b, int)
        assert 0 <= a < b <= T
        assert a > prev_end  # sorted and non-overlapping
        assert b - a >= min_len
        prev_end = b
    if truth is not None:
        assert len(segs) == len(truth)
        for (a, b), (ts, te) in zip(segs, truth):
            assert abs(a - ts) <= 3, (a, ts)
            assert abs(b - te) <= 3, (b, te)


# --------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_segment_four_chars_with_stroke_prob(seed):
    tail, prob, truth = make_word_trajectory(4, seed=seed)
    segs = segment_characters(tail, prob)
    _check_segments(segs, len(tail), truth)


def test_segment_four_chars_without_stroke_prob():
    tail, prob, truth = make_word_trajectory(4, seed=3)
    segs = segment_characters(tail, None)
    _check_segments(segs, len(tail), truth)


@pytest.mark.parametrize("use_prob", [True, False])
def test_segment_two_chars(use_prob):
    tail, prob, truth = make_word_trajectory(2, seed=4)
    segs = segment_characters(tail, prob if use_prob else None)
    _check_segments(segs, len(tail), truth)


@pytest.mark.parametrize("use_prob", [True, False])
def test_segment_single_char(use_prob):
    tail, prob, truth = make_word_trajectory(1, seed=5)
    segs = segment_characters(tail, prob if use_prob else None)
    _check_segments(segs, len(tail), truth)
    assert len(segs) == 1


def test_segment_ignores_idle_prefix_suffix():
    tail, prob, truth = make_word_trajectory(2, seed=6)
    idle_head = np.tile(tail[0], (10, 1))
    idle_foot = np.tile(tail[-1], (10, 1))
    tail2 = np.concatenate([idle_head, tail, idle_foot], axis=0)
    prob2 = np.concatenate([np.full(10, 0.05), prob, np.full(10, 0.05)])
    shifted = [(a + 10, b + 10) for a, b in truth]
    segs = segment_characters(tail2, prob2)
    _check_segments(segs, len(tail2), shifted)
    segs_none = segment_characters(tail2, None)
    _check_segments(segs_none, len(tail2), shifted)


def test_segment_absorbs_spurious_blip():
    tail, prob, truth = make_word_trajectory(4, seed=9)
    g_start, g_end = truth[1][1], truth[2][0]
    mid = (g_start + g_end) // 2
    prob[mid : mid + 2] = 0.95  # 2-frame spurious pen-down mark in the gap
    segs = segment_characters(tail, prob)
    assert len(segs) == 4  # blip absorbed into a neighbour, not a new char
    prev_end = -1
    for a, b in segs:
        assert 0 <= a < b <= len(tail)
        assert a > prev_end
        assert b - a >= 8
        prev_end = b


def test_segment_degenerate_inputs():
    assert segment_characters(np.zeros((0, 2))) == []
    # fully stationary tail: no motion -> nothing to segment
    assert segment_characters(np.full((50, 2), 0.3)) == []
    # non-finite samples are tolerated (interpolated internally)
    tail = np.array([[0.1, 0.1], [np.nan, 0.2], [0.3, 0.1]])
    out = segment_characters(tail, np.array([0.9, 0.9, 0.9]))
    assert isinstance(out, list)


# --------------------------------------------------------------------------
# spell corrector
# --------------------------------------------------------------------------

@pytest.fixture
def small_corrector(tmp_path):
    words = ["hello", "world", "the", "zebra", "seed"]
    p = tmp_path / "words.txt"
    p.write_text("\n".join(words) + "\n")
    return SpellCorrector(str(p))


def test_correct_typo(small_corrector):
    assert small_corrector.correct("helo") == "hello"
    assert small_corrector.correct("wrold") == "world"


def test_correct_case_preservation(small_corrector):
    assert small_corrector.correct("Helo") == "Hello"
    assert small_corrector.correct("hello") == "hello"
    assert small_corrector.correct("THE") == "THE"  # exact match -> unchanged
    # 'teeh' is within 2 of both 'the' and 'seed'; same-first-letter wins
    assert small_corrector.correct("Teeh") == "The"


def test_correct_gibberish_unchanged(small_corrector):
    assert small_corrector.correct("mxqzj") == "mxqzj"
    assert small_corrector.correct("qwxzjkv") == "qwxzjkv"
    assert small_corrector.correct("") == ""


def test_candidates(small_corrector):
    c = small_corrector.candidates("helo", topk=3)
    assert len(c) <= 3
    assert "hello" in c
    assert small_corrector.candidates("hello") == ["hello"]  # exact short-circuit
    assert small_corrector.candidates("q" * 40) == []  # longer than any word


def test_max_word_len_filter(tmp_path):
    p = tmp_path / "w.txt"
    p.write_text("hello\nzebra\nworld\n")
    sc = SpellCorrector(str(p), max_word_len=4)
    assert sc.candidates("helo", topk=10) == []  # all words filtered by length
    assert sc.correct("helo") == "helo"


def test_missing_wordlist_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SpellCorrector(str(tmp_path / "nope.txt"))


def test_default_wordlist_membership():
    # Works with /usr/share/dict/words when present, else the embedded
    # fallback; both contain 'hello' within distance 1 of 'helo'.
    sc = SpellCorrector()
    assert "hello" in sc.candidates("helo", topk=50)
    assert isinstance(sc.correct("Helo"), str)