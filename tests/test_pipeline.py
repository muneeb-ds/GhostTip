"""End-to-end smoke test: tiny synthetic datasets -> 1-epoch training -> inference -> eval."""
from __future__ import annotations

import json

import numpy as np
import pytest

from hh.cli import _synthesize_text
from hh.decode.decode import Inferencer
from hh.synth.dataset import SynthConfig, build_isolated_dataset, build_words_dataset, save_dataset


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("hh")
    data, art = tmp / "data", tmp / "artifacts"
    data.mkdir()
    art.mkdir()
    cfg = SynthConfig(n_isolated_per_char=2, n_words=6, seed=123)
    iso = build_isolated_dataset(cfg)
    words = build_words_dataset(cfg)
    save_dataset(iso, str(data / "isolated.npz"))
    save_dataset(words, str(data / "words.npz"))

    from hh.train import train_clf, train_recon, train_stroke

    train_stroke.train(str(data / "words.npz"), str(art / "stroke_unet.pt"), epochs=1, batch_size=2, seed=0, verbose=False)
    train_recon.train(str(data / "isolated.npz"), str(art / "recon_lstm.pt"), epochs=1, batch_size=8, seed=0, verbose=False)
    train_clf.train(str(data / "isolated.npz"), str(art / "char_transformer.pt"), epochs=1, batch_size=8, seed=0, verbose=False)
    return tmp, data, art


def test_artifacts_and_inferencer(tiny):
    _, data, art = tiny
    for name in ("stroke_unet.pt", "recon_lstm.pt", "char_transformer.pt"):
        assert (art / name).exists()

    infer = Inferencer.from_artifacts(art, device="cpu")
    tip_mm, mask, char_at, tail = _synthesize_text("Hi", seed=5)
    pred = infer.predict(tail, spell=True)
    assert isinstance(pred.raw_text, str) and len(pred.raw_text) >= 1
    assert len(pred.labels) == len(pred.probs) == len(pred.segments)
    assert np.isfinite(pred.stroke_prob).all()
    assert pred.stroke_prob.shape == (len(tail),)
    assert pred.tip.shape == (len(tail), 2)
    for s, e in pred.segments:
        assert 0 <= s < e <= len(tail)

    # no-spell path returns the raw string
    pred2 = infer.predict(tail, spell=False)
    assert pred2.text == pred2.raw_text

    # NaN-robust track
    tail_nan = tail.copy()
    tail_nan[2:4] = np.nan
    pred3 = infer.predict(tail_nan, spell=False)
    assert isinstance(pred3.raw_text, str)


def test_eval_runs(tiny):
    from hh.eval.run_eval import run_eval

    tmp, data, art = tiny
    rep = run_eval(data, art, art / "eval_report.json", device="cpu", max_words=4)
    assert (art / "eval_report.json").exists()
    loaded = json.loads((art / "eval_report.json").read_text())
    for key in (
        "stroke_val_f1",
        "recon_val_mse",
        "isolated_clf_acc_gt_tip",
        "e2e_cer_raw",
        "e2e_exact_word_acc_corrected",
        "e2e_n_words",
    ):
        assert key in loaded
    assert 0.0 <= rep["e2e_cer_raw"]
