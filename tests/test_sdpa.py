"""Regression tests for the hand-written SDPA implementation.

    conda activate llm
    cd ~/projects/llm-stage0
    pytest -q tests/
"""

from __future__ import annotations

import math
import os
import sys

import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from step2_sdpa_exercise import (  # noqa: E402
    build_causal_mask,
    loop_reference,
    merge_heads,
    repeat_kv,
    scaled_dot_product_attention,
    split_heads,
)
from step3_align_multihead import ManualMHA  # noqa: E402


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.mark.parametrize("T", [1, 2, 5, 16])
def test_causal_mask_values(T):
    m = build_causal_mask(T)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    lower = ~upper
    assert m.shape == (T, T)
    assert torch.isinf(m[upper]).all() and (m[upper] < 0).all()
    assert (m[lower] == 0).all()


@pytest.mark.parametrize("shape", [(1, 1, 4, 8), (2, 3, 5, 16), (3, 2, 7, 4)])
def test_matches_loop_reference(shape):
    B, H, T, d = shape
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    mask = build_causal_mask(T)
    ref = loop_reference(q, k, v, mask)
    assert ref.dtype == torch.float64
    assert torch.allclose(
        scaled_dot_product_attention(q, k, v, mask).double(), ref, atol=1e-5)
    assert torch.allclose(
        scaled_dot_product_attention(q, k, v, None).double(), loop_reference(q, k, v, None), atol=1e-5)


def test_attention_rows_are_distributions():
    B, H, T, d = 2, 3, 6, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    mask = build_causal_mask(T)
    a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(d) + mask, dim=-1)
    assert torch.allclose(a.sum(-1), torch.ones(B, H, T), atol=1e-6)
    assert (a >= 0).all()
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert a[..., upper].abs().max() == 0.0


def test_position_zero_equals_first_value():
    B, H, T, d = 2, 2, 5, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    out = scaled_dot_product_attention(q, k, v, build_causal_mask(T))
    assert torch.allclose(out[:, :, 0], v[:, :, 0], atol=1e-6)


def test_prefix_invariance():
    B, H, T, d = 2, 2, 9, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    full = scaled_dot_product_attention(q, k, v, build_causal_mask(T))
    for t in range(1, T + 1):
        part = scaled_dot_product_attention(
            q[:, :, :t], k[:, :, :t], v[:, :, :t], build_causal_mask(t))
        assert torch.allclose(part, full[:, :, :t], atol=1e-6)


def test_future_perturbation_does_not_leak_backwards():
    B, H, T, d = 2, 2, 10, 8
    x = torch.randn(B, H, T, d)
    mask = build_causal_mask(T)
    a = scaled_dot_product_attention(x, x, x, mask)
    x2 = x.clone()
    x2[:, :, 6:] = torch.randn(B, H, T - 6, d)
    b = scaled_dot_product_attention(x2, x2, x2, mask)
    assert torch.allclose(a[:, :, :6], b[:, :, :6], atol=1e-6)
    assert not torch.allclose(a[:, :, 6:], b[:, :, 6:], atol=1e-6)


def test_mask_broadcasting_equivalence():
    B, H, T, d = 2, 3, 5, 8
    q, k, v = (torch.randn(B, H, T, d) for _ in range(3))
    m = build_causal_mask(T)
    ref = scaled_dot_product_attention(q, k, v, m)
    for shaped in (m[None, None].expand(B, 1, T, T), m[None, None].expand(B, H, T, T), m[None, None]):
        assert torch.allclose(scaled_dot_product_attention(q, k, v, shaped), ref, atol=1e-6)


def test_all_masked_row_semantics():
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    w_inf = torch.softmax(torch.full_like(logits, float("-inf")), dim=-1)
    w_min = torch.softmax(torch.full_like(logits, torch.finfo(logits.dtype).min), dim=-1)
    assert torch.isnan(w_inf).any()
    assert torch.isfinite(w_min).all()
    assert torch.allclose(w_min, torch.full_like(w_min, 1 / 3), atol=1e-6)


@pytest.mark.parametrize("n_rep", [1, 2, 3])
def test_repeat_kv(n_rep):
    B, G, T, d = 2, 3, 4, 8
    kv = torch.randn(B, G, T, d)
    rep = repeat_kv(kv, n_rep)
    assert rep.shape == (B, G * n_rep, T, d)
    for g in range(G):
        assert torch.equal(rep[:, g * n_rep:(g + 1) * n_rep], kv[:, g:g + 1].expand(B, n_rep, T, d))


def test_split_merge_heads_roundtrip():
    B, T, H, d_head = 2, 5, 4, 8
    x = torch.randn(B, T, H * d_head)
    assert torch.allclose(merge_heads(split_heads(x, H)), x, atol=0)


@pytest.mark.parametrize("d_model,n_heads", [(32, 4), (64, 4), (96, 8)])
@pytest.mark.parametrize("causal", [False, True])
def test_align_with_nn_multiheadattention(d_model, n_heads, causal):
    B, T = 2, 6
    x = torch.randn(B, T, d_model)
    mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    manual = ManualMHA.from_torch_mha(mha)
    mask = build_causal_mask(T) if causal else None
    ref, _ = mha(x, x, x, attn_mask=mask, need_weights=False)
    mine = manual(x, mask)
    assert torch.allclose(mine, ref, atol=1e-5), (mine - ref).abs().max().item()


def test_gradients_align_with_nn_multiheadattention():
    B, T, d_model, n_heads = 2, 6, 64, 4
    x = torch.randn(B, T, d_model, requires_grad=True)
    mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    manual = ManualMHA.from_torch_mha(mha)
    mask = build_causal_mask(T)

    manual(x, mask).pow(2).mean().backward()
    mha.zero_grad(set_to_none=True)
    x.grad = None
    mha(x, x, x, attn_mask=mask, need_weights=False)[0].pow(2).mean().backward()

    assert torch.allclose(manual.W_q.grad, mha.in_proj_weight.grad[0:d_model], atol=1e-5)
    assert torch.allclose(manual.W_o.grad, mha.out_proj.weight.grad, atol=1e-5)


def test_attention_matches_module_weights():
    B, T, d_model, n_heads = 1, 5, 32, 4
    x = torch.randn(B, T, d_model)
    mha = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
    manual = ManualMHA.from_torch_mha(mha)
    mask = build_causal_mask(T)
    _, w = mha(x, x, x, attn_mask=mask, need_weights=True, average_attn_weights=False)
    assert torch.allclose(manual.attention_matrix(x, mask), w, atol=1e-6)
