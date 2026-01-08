import torch

from model.layer_norm import LayerNorm


def test_layer_norm_stats():
    ln = LayerNorm(512)
    x = torch.randn(2, 10, 512)
    out = ln(x)
    assert abs(out.mean().item()) < 0.1
    assert abs(out.std().item() - 1.0) < 0.2
