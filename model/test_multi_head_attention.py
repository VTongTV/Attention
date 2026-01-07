import torch

from model.multi_head_attention import MultiHeadAttention


def test_mha_output_shape():
    mha = MultiHeadAttention(h=8, d_model=512)
    x = torch.randn(2, 10, 512)
    out = mha(x, x, x)
    assert out.shape == (2, 10, 512)


def test_mha_causal_mask():
    mha = MultiHeadAttention(h=8, d_model=512)
    x = torch.randn(2, 4, 512)
    mask = torch.tril(torch.ones(1, 1, 4, 4)).bool()
    out = mha(x, x, x, mask=mask)
    assert out.shape == (2, 4, 512)


def test_mha_padding_mask():
    mha = MultiHeadAttention(h=8, d_model=512)
    x = torch.randn(2, 10, 512)
    mask = torch.ones(1, 1, 10).bool()
    mask[:, :, 8:] = False
    out = mha(x, x, x, mask=mask)
    assert out.shape == (2, 10, 512)
