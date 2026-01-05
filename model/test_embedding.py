import math

import torch

from model.embedding import TokenEmbedding


def test_embedding_scale():
    d_model = 512
    vocab_size = 1000
    emb = TokenEmbedding(vocab_size, d_model)
    x = torch.tensor([[1, 2, 3]])
    out = emb(x)
    assert out.shape == (1, 3, d_model)
    raw = emb.lut(x)
    assert torch.allclose(out, raw * math.sqrt(d_model), atol=1e-5)
