import torch

from model.learned_positional import LearnedPositionalEmbedding


def test_learned_positional_shape():
    pe = LearnedPositionalEmbedding(5000, 512)
    x = torch.zeros(2, 10, 512)
    out = pe(x)
    assert out.shape == (2, 10, 512)
