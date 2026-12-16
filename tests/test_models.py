"""Unit tests for the hh.models pipeline modules.

Covers StrokeUNet1D, TrajReconstructor and CharTransformer: output shapes for
various batch sizes and sequence lengths (including lengths not divisible by
2**depth, e.g. 37, and the dataset default 96), finite outputs, gradient flow
to every parameter, eval-mode determinism, and sanity bounds on parameter
counts for the default configurations.
"""
from __future__ import annotations

import pytest
import torch

from hh.schema import NUM_CLASSES
from hh.models.unet1d import StrokeUNet1D
from hh.models.recon import TrajReconstructor
from hh.models.char_transformer import CharTransformer

torch.manual_seed(0)

BATCHES = (1, 3, 8)
# Lengths not divisible by 2**depth (37), the dataset default (96), tiny T.
UNET_T = (1, 2, 3, 7, 37, 96, 128)
RECON_T = (1, 7, 37, 96)
TRANSFORMER_T = (2, 3, 5, 37, 96, 256)


def _param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _assert_grads_reach_all_params(model: torch.nn.Module) -> None:
    for name, p in model.named_parameters():
        assert p.requires_grad, f"{name} does not require grad"
        assert p.grad is not None, f"no gradient reached {name}"


# ---------------------------------------------------------------- StrokeUNet1D


@pytest.mark.parametrize("t_len", UNET_T)
@pytest.mark.parametrize("batch", BATCHES)
def test_unet_output_shape_exact(t_len: int, batch: int) -> None:
    model = StrokeUNet1D()
    out = model(torch.randn(batch, t_len, 2))
    assert out.shape == (batch, t_len)  # exact crop, no off-by-one padding
    assert torch.isfinite(out).all()


def test_unet_odd_lengths_not_divisible_by_8() -> None:
    model = StrokeUNet1D()
    for t_len in (37, 41, 93, 127):
        out = model(torch.randn(2, t_len, 2))
        assert out.shape == (2, t_len)


@pytest.mark.parametrize("depth", (1, 2, 4))
def test_unet_other_depths(depth: int) -> None:
    model = StrokeUNet1D(base=16, depth=depth)
    out = model(torch.randn(2, 37, 2))
    assert out.shape == (2, 37)
    assert torch.isfinite(out).all()


def test_unet_custom_in_ch() -> None:
    model = StrokeUNet1D(in_ch=5)
    assert model(torch.randn(3, 37, 5)).shape == (3, 37)


def test_unet_gradients_flow_to_all_params() -> None:
    model = StrokeUNet1D()
    model.train()
    loss = model(torch.randn(2, 37, 2)).sum()
    loss.backward()
    _assert_grads_reach_all_params(model)


def test_unet_param_count_default_config() -> None:
    n = _param_count(StrokeUNet1D())
    assert 20_000 < n < 150_000  # "a few 10k-100k params" for base=32


def test_unet_eval_deterministic() -> None:
    model = StrokeUNet1D().eval()
    x = torch.randn(2, 37, 2)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


# ---------------------------------------------------------- TrajReconstructor


@pytest.mark.parametrize("t_len", RECON_T)
@pytest.mark.parametrize("batch", BATCHES)
def test_recon_output_shape(t_len: int, batch: int) -> None:
    model = TrajReconstructor()
    out = model(torch.randn(batch, t_len, 2))
    assert out.shape == (batch, t_len, 2)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("hidden", ((32, 32, 64), (64,), (128, 256), (16, 16, 16, 16)))
def test_recon_hidden_variants(hidden: tuple[int, ...]) -> None:
    model = TrajReconstructor(hidden=hidden)
    out = model(torch.randn(2, 37, 2))
    assert out.shape == (2, 37, 2)
    assert torch.isfinite(out).all()


def test_recon_custom_in_ch() -> None:
    model = TrajReconstructor(in_ch=4)
    assert model(torch.randn(2, 16, 4)).shape == (2, 16, 2)


def test_recon_gradients_flow_to_all_params() -> None:
    model = TrajReconstructor()
    model.train()
    loss = model(torch.randn(2, 37, 2)).sum()
    loss.backward()
    _assert_grads_reach_all_params(model)


def test_recon_eval_deterministic() -> None:
    model = TrajReconstructor().eval()
    x = torch.randn(2, 37, 2)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


# ------------------------------------------------------------ CharTransformer


@pytest.mark.parametrize("t_len", TRANSFORMER_T)
@pytest.mark.parametrize("batch", BATCHES)
def test_transformer_output_shape(t_len: int, batch: int) -> None:
    model = CharTransformer()
    out = model(torch.randn(batch, t_len, 2))
    assert out.shape == (batch, NUM_CLASSES)  # [B, 72]
    assert torch.isfinite(out).all()


def test_transformer_default_num_classes() -> None:
    model = CharTransformer()
    assert model.num_classes == NUM_CLASSES == 72
    assert model(torch.randn(2, 96, 2)).shape == (2, 72)


def test_transformer_custom_num_classes_and_in_ch() -> None:
    model = CharTransformer(num_classes=10, in_ch=3)
    out = model(torch.randn(2, 37, 3))
    assert out.shape == (2, 10)
    assert model.num_classes == 10


@pytest.mark.parametrize("n_layers,n_heads", ((1, 2), (6, 8)))
def test_transformer_layer_head_variants(n_layers: int, n_heads: int) -> None:
    model = CharTransformer(n_layers=n_layers, n_heads=n_heads)
    out = model(torch.randn(2, 37, 2))
    assert out.shape == (2, NUM_CLASSES)


def test_transformer_gradients_flow_to_all_params() -> None:
    model = CharTransformer()
    model.train()
    loss = model(torch.randn(2, 37, 2)).sum()
    loss.backward()
    _assert_grads_reach_all_params(model)


def test_transformer_param_count_default_config() -> None:
    n = _param_count(CharTransformer())
    assert 100_000 <= n <= 500_000  # ~100k-500k for defaults


def test_transformer_eval_deterministic() -> None:
    model = CharTransformer().eval()
    x = torch.randn(3, 96, 2)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))


def test_transformer_positional_buffer_registered() -> None:
    from hh.models.char_transformer import _MAX_POS_LEN

    model = CharTransformer()
    buffers = dict(model.named_buffers())
    assert "pos_enc" in buffers
    assert model.pos_enc.shape == (_MAX_POS_LEN, 64)  # [max_len, d_model]
    # Persistent buffer: part of the state dict, moves with .to(device).
    assert "pos_enc" in model.state_dict()
    assert torch.isfinite(model.pos_enc).all()
    # Sinusoidal values live in [-1, 1].
    assert model.pos_enc.abs().max().item() <= 1.0 + 1e-6
    # Fallback path for T beyond the buffer (arbitrary-length support).
    assert model._positional(_MAX_POS_LEN + 100, torch.device("cpu"), torch.float32).shape == (
        _MAX_POS_LEN + 100,
        64,
    )
