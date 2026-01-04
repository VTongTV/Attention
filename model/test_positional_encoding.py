import math

import torch

from model.positional_encoding import SinusoidalPositionalEncoding


def test_pe_values():
    d_model = 512
    pe = SinusoidalPositionalEncoding(d_model, dropout=0.0)
    pos = 0
    i = 0
    expected_sin = math.sin(pos / (10000 ** (2 * i / d_model)))
    expected_cos = math.cos(pos / (10000 ** (2 * i / d_model)))
    assert abs(pe.pe[0, pos, 2 * i].item() - expected_sin) < 1e-5
    assert abs(pe.pe[0, pos, 2 * i + 1].item() - expected_cos) < 1e-5


def test_pe_shape():
    pe = SinusoidalPositionalEncoding(512, dropout=0.0)
    x = torch.zeros(1, 10, 512)
    out = pe(x)
    assert out.shape == (1, 10, 512)
