import math

import torch

from model.attention import scaled_dot_product_attention


def test_attention_no_mask():
    q = torch.randn(1, 8, 10, 64)
    k = torch.randn(1, 8, 10, 64)
    v = torch.randn(1, 8, 10, 64)
    out, attn = scaled_dot_product_attention(q, k, v)
    assert out.shape == (1, 8, 10, 64)
    assert attn.shape == (1, 8, 10, 10)


def test_attention_causal_mask():
    q = torch.randn(1, 8, 4, 64)
    k = torch.randn(1, 8, 4, 64)
    v = torch.randn(1, 8, 4, 64)
    mask = torch.tril(torch.ones(1, 1, 4, 4)).bool()
    out, attn = scaled_dot_product_attention(q, k, v, mask=mask)
    assert out.shape == (1, 8, 4, 64)
    assert (attn[:, :, 0, 1:] == 0).all()


def test_scaling_variance():
    d_k = 64
    q = torch.randn(1, 1, 100, d_k)
    k = torch.randn(1, 1, 100, d_k)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    var = scores.var().item()
    assert abs(var - 1.0) < 0.5
