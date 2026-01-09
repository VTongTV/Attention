import torch

from model.add_norm import AddNorm


def test_add_norm_shape():
    an = AddNorm(size=512, dropout=0.1)
    x = torch.randn(2, 10, 512)
    sub = torch.randn(2, 10, 512)
    out = an(x, sub)
    assert out.shape == (2, 10, 512)
