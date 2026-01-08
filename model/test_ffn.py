import torch

from model.ffn import PositionWiseFFN


def test_ffn_output_shape():
    ffn = PositionWiseFFN(d_model=512, d_ff=2048)
    x = torch.randn(2, 10, 512)
    out = ffn(x)
    assert out.shape == (2, 10, 512)


def test_ffn_different_d_ff():
    ffn = PositionWiseFFN(d_model=256, d_ff=1024)
    x = torch.randn(1, 5, 256)
    out = ffn(x)
    assert out.shape == (1, 5, 256)
